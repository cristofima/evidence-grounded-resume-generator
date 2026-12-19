"""The evidence ledger kept in DynamoDB: the same JSON as the local file, split into items of one save.

Items of a ledger share the partition key `ledgerId`. `META` names the current revision and the token of the save
that wrote it; every other item belongs to one save (`r<revision>-<token>#<section>#<n>`) and carries one entry of the
JSON as text: a theme, a question, or a chunk of the cached triage or of the clarified record IDs (AWS's guidance for
data above the 400 KB item limit: split it into items under one partition key, ordered by sort key). A save writes its
items, then switches `META` under a condition on the revision it read, then deletes every item of the old revision,
so a reader never sees a mix and a concurrent save is refused instead of lost, without touching the winner's items.
Every item can expire with the job data unless the user keeps the ledger.

It uses the low-level DynamoDB client: AWS no longer adds features to the boto3 resource interface.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Callable

from botocore.exceptions import ClientError

from ..evidence.ledger import LEDGER_VERSION, Ledger

CHUNK_CHARS = 300_000  # below DynamoDB's 400 KB item limit with room for the keys
BATCH_SIZE = 25  # BatchWriteItem's limit per request
MAX_BATCH_ATTEMPTS = 6
META = "META"


class LedgerConflict(RuntimeError):
    """Another save changed the ledger after it was read; this run's changes were not stored."""


def _chunks(text: str) -> list[str]:
    return [text[start:start + CHUNK_CHARS] for start in range(0, len(text), CHUNK_CHARS)] or [""]


def _revision(revision: int) -> str:
    return f"r{revision:08d}-"


def to_items(ledger: Ledger, prefix: str) -> list[tuple[str, str]]:
    """The ledger as (sort key, JSON text) pairs of one save."""
    data = ledger.to_dict()
    items = [(f"{prefix}theme#{n:06d}", json.dumps(theme, ensure_ascii=False)) for n, theme in enumerate(data["themes"])]
    items += [(f"{prefix}question#{n:06d}", json.dumps(question, ensure_ascii=False))
              for n, question in enumerate(data["questions"])]
    for section in ("triage", "clarified"):
        text = json.dumps(data[section], ensure_ascii=False)
        items += [(f"{prefix}{section}#{n:06d}", chunk) for n, chunk in enumerate(_chunks(text))]
    return items


def from_items(items: list[tuple[str, str]], version: int) -> Ledger:
    """Rebuild a ledger from the (sort key, JSON text) pairs of one save; validated like a local file."""
    sections: dict[str, list[tuple[str, str]]] = {"theme": [], "question": [], "triage": [], "clarified": []}
    for key, text in items:
        _, section, order = key.split("#")
        sections[section].append((order, text))
    joined = {name: "".join(text for _, text in sorted(parts)) for name, parts in sections.items()}
    data = {
        "version": version,
        "triage": json.loads(joined["triage"]) if joined["triage"] else None,
        "themes": [json.loads(text) for _, text in sorted(sections["theme"])],
        "clarified": json.loads(joined["clarified"]) if joined["clarified"] else [],
        "questions": [json.loads(text) for _, text in sorted(sections["question"])],
    }
    return Ledger.from_dict(data, "stored ledger")


class LedgerStore:
    """Load and save ledgers in a table with partition key `ledgerId` and sort key `item`."""

    def __init__(self, client: Any, table_name: str, sleep: Callable[[float], None] = time.sleep) -> None:
        self.client, self.table, self.sleep = client, table_name, sleep

    def _keys(self, ledger_id: str, prefix: str) -> list[tuple[str, str]]:
        """(sort key, data) of every item whose sort key starts with `prefix`."""
        pages = self.client.get_paginator("query").paginate(
            TableName=self.table, ConsistentRead=True,
            KeyConditionExpression="ledgerId = :id AND begins_with(#item, :prefix)",
            ExpressionAttributeNames={"#item": "item"},
            ExpressionAttributeValues={":id": {"S": ledger_id}, ":prefix": {"S": prefix}})
        return [(item["item"]["S"], item.get("data", {}).get("S", "")) for page in pages for item in page["Items"]]

    def load(self, ledger_id: str) -> tuple[Ledger, int | None]:
        """The current ledger and its revision; a ledger never saved is empty with revision None."""
        meta = self.client.get_item(TableName=self.table, ConsistentRead=True,
                                    Key={"ledgerId": {"S": ledger_id}, "item": {"S": META}}).get("Item")
        if not meta:
            return Ledger(), None
        revision = int(meta["revision"]["N"])
        prefix = f"{_revision(revision)}{meta['token']['S']}#"
        return from_items(self._keys(ledger_id, prefix), int(meta["version"]["N"])), revision

    def save(self, ledger_id: str, ledger: Ledger, read_revision: int | None, expires_at: int | None) -> int:
        """Store the ledger as the revision after `read_revision`; raises LedgerConflict if another save won."""
        revision, token = (read_revision or 0) + 1, uuid.uuid4().hex[:12]
        expiry = {} if expires_at is None else {"expiresAt": {"N": str(expires_at)}}
        written = to_items(ledger, f"{_revision(revision)}{token}#")
        self._batch(ledger_id, [{"PutRequest": {"Item": {
            "ledgerId": {"S": ledger_id}, "item": {"S": key}, "data": {"S": text}, **expiry}}} for key, text in written])
        condition: dict[str, Any] = (
            {"ConditionExpression": "attribute_not_exists(ledgerId)"} if read_revision is None else
            {"ConditionExpression": "#revision = :read", "ExpressionAttributeNames": {"#revision": "revision"},
             "ExpressionAttributeValues": {":read": {"N": str(read_revision)}}})
        try:
            self.client.put_item(TableName=self.table, Item={
                "ledgerId": {"S": ledger_id}, "item": {"S": META}, "version": {"N": str(LEDGER_VERSION)},
                "revision": {"N": str(revision)}, "token": {"S": token}, **expiry}, **condition)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                raise
            self._delete(ledger_id, [key for key, _ in written])
            raise LedgerConflict(ledger_id) from error
        if read_revision is not None:
            # Every save of the old revision, including one that crashed before switching META.
            self._delete(ledger_id, [key for key, _ in self._keys(ledger_id, _revision(read_revision))])
        return revision

    def _delete(self, ledger_id: str, keys: list[str]) -> None:
        self._batch(ledger_id, [{"DeleteRequest": {"Key": {"ledgerId": {"S": ledger_id}, "item": {"S": key}}}}
                                for key in keys])

    def _batch(self, ledger_id: str, requests: list[dict[str, Any]]) -> None:
        """BatchWriteItem is not atomic: resend what DynamoDB returns unprocessed, with exponential backoff."""
        for start in range(0, len(requests), BATCH_SIZE):
            pending = requests[start:start + BATCH_SIZE]
            for attempt in range(MAX_BATCH_ATTEMPTS):
                reply = self.client.batch_write_item(RequestItems={self.table: pending})
                pending = reply.get("UnprocessedItems", {}).get(self.table, [])
                if not pending:
                    break
                self.sleep(min(0.05 * 2 ** attempt, 2.0))
            else:
                raise RuntimeError(f"ledger {ledger_id}: DynamoDB left {len(pending)} write(s) unprocessed")

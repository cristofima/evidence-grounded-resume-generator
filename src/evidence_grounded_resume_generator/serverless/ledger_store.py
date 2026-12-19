"""The evidence ledger kept in DynamoDB: the same JSON as the local file, split into items of one save.

Items of a ledger share the partition key `ledgerId`. `META` names the current revision and the token of the save
that wrote it; every other item belongs to one save (`r<revision>-<token>#<section>#<n>`) and carries one entry of the
JSON as text: a theme, a question, or a chunk of the cached triage or of the clarified record IDs (AWS's guidance for
data above the 400 KB item limit: split it into items under one partition key, ordered by sort key). A save writes its
items, then switches `META` under a condition on the revision it read, then deletes every item of the old revision,
so a concurrent save is refused instead of lost, without touching the winner's items. META also records how
many items its save wrote, so a read that races a save notices it and reads again instead of using part of a ledger.
Every item can expire with the job data unless the user keeps the ledger.

It uses the low-level DynamoDB client: AWS no longer adds features to the boto3 resource interface.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from botocore.exceptions import ClientError

from ..evidence.activity import InputError
from ..evidence.ledger import LEDGER_VERSION, Ledger

CHUNK_CHARS = 90_000  # at most 4 UTF-8 bytes per character, so a chunk stays below the 400 KB item limit
MAX_ITEM_BYTES = 380_000
BATCH_SIZE = 25  # BatchWriteItem's limit per request
MAX_BATCH_ATTEMPTS = 6
MAX_LOAD_ATTEMPTS = 3
META = "META"


class LedgerStoreError(RuntimeError):
    """The store could not read or write a ledger consistently; nothing partial was used or kept."""


class LedgerConflict(LedgerStoreError):
    """Another save changed the ledger after it was read; this run's changes were not stored."""


@dataclass(frozen=True)
class StoredLedger:
    ledger: Ledger
    revision: int | None  # the revision a save must find in META; None when there is no META
    kept: bool  # saved without an expiry, so later saves keep it unless a job says otherwise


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
    try:
        data = {
            "version": version,
            "triage": json.loads(joined["triage"]) if joined["triage"] else None,
            "themes": [json.loads(text) for _, text in sorted(sections["theme"])],
            "clarified": json.loads(joined["clarified"]) if joined["clarified"] else [],
            "questions": [json.loads(text) for _, text in sorted(sections["question"])],
        }
    except json.JSONDecodeError as error:
        raise InputError([f"stored ledger: an item is not valid JSON: {error.msg}"]) from error
    return Ledger.from_dict(data, "stored ledger")


class LedgerStore:
    """Load and save ledgers in a table with partition key `ledgerId` and sort key `item`."""

    def __init__(self, client: Any, table_name: str, sleep: Callable[[float], None] = time.sleep,
                 now: Callable[[], float] = time.time) -> None:
        self.client, self.table, self.sleep, self.now = client, table_name, sleep, now

    def _keys(self, ledger_id: str, prefix: str) -> list[tuple[str, str]]:
        """(sort key, data) of every item whose sort key starts with `prefix`."""
        pages = self.client.get_paginator("query").paginate(
            TableName=self.table, ConsistentRead=True,
            KeyConditionExpression="ledgerId = :id AND begins_with(#item, :prefix)",
            ExpressionAttributeNames={"#item": "item"},
            ExpressionAttributeValues={":id": {"S": ledger_id}, ":prefix": {"S": prefix}})
        return [(item["item"]["S"], item.get("data", {}).get("S", "")) for page in pages for item in page["Items"]]

    def load(self, ledger_id: str) -> StoredLedger:
        """The current ledger, its revision and whether it is kept.

        A ledger never saved is empty. An expired one is empty too, because TTL deletes its items one by one and
        late; its revision is still returned so the next save replaces it. META records how many items its save
        wrote: a read that finds another count raced a save, so it is read again, and refused if that keeps happening.
        """
        for _ in range(MAX_LOAD_ATTEMPTS):
            meta = self.client.get_item(TableName=self.table, ConsistentRead=True,
                                        Key={"ledgerId": {"S": ledger_id}, "item": {"S": META}}).get("Item")
            if not meta:
                return StoredLedger(Ledger(), None, False)
            revision = int(meta["revision"]["N"])
            expires = meta.get("expiresAt")
            if expires is not None and int(expires["N"]) <= self.now():
                return StoredLedger(Ledger(), revision, False)
            items = self._keys(ledger_id, f"{_revision(revision)}{meta['token']['S']}#")
            if len(items) == int(meta["items"]["N"]):
                return StoredLedger(from_items(items, int(meta["version"]["N"])), revision, expires is None)
        raise LedgerStoreError(f"ledger {ledger_id} changed while it was read")

    def save(self, ledger_id: str, ledger: Ledger, read_revision: int | None, expires_at: int | None) -> int:
        """Store the ledger as the revision after `read_revision`; raises LedgerConflict if another save won.

        If the save fails before META points at it, its own items are removed (best effort; any left over are
        removed by the save that later replaces that revision).
        """
        revision, token = (read_revision or 0) + 1, uuid.uuid4().hex[:12]
        expiry = {} if expires_at is None else {"expiresAt": {"N": str(expires_at)}}
        written = to_items(ledger, f"{_revision(revision)}{token}#")
        for key, text in written:
            if len(text.encode("utf-8")) + len(key) + len(ledger_id) + 64 > MAX_ITEM_BYTES:
                raise LedgerStoreError(f"ledger {ledger_id}: item {key} is too large for DynamoDB")
        condition: dict[str, Any] = (
            {"ConditionExpression": "attribute_not_exists(ledgerId)"} if read_revision is None else
            {"ConditionExpression": "#revision = :read", "ExpressionAttributeNames": {"#revision": "revision"},
             "ExpressionAttributeValues": {":read": {"N": str(read_revision)}}})
        try:
            self._batch(ledger_id, [{"PutRequest": {"Item": {
                "ledgerId": {"S": ledger_id}, "item": {"S": key}, "data": {"S": text}, **expiry}}}
                for key, text in written])
            self.client.put_item(TableName=self.table, Item={
                "ledgerId": {"S": ledger_id}, "item": {"S": META}, "version": {"N": str(LEDGER_VERSION)},
                "revision": {"N": str(revision)}, "token": {"S": token}, "items": {"N": str(len(written))},
                **expiry}, **condition)
        except (ClientError, LedgerStoreError) as error:
            self._discard(ledger_id, [key for key, _ in written])
            if isinstance(error, ClientError) and \
                    error.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                raise LedgerConflict(ledger_id) from error
            raise
        if read_revision is not None:
            # Every save of the old revision, including one that failed before switching META.
            self._delete(ledger_id, [key for key, _ in self._keys(ledger_id, _revision(read_revision))])
        return revision

    def _discard(self, ledger_id: str, keys: list[str]) -> None:
        try:
            self._delete(ledger_id, keys)
        except (ClientError, LedgerStoreError):
            pass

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
                raise LedgerStoreError(f"ledger {ledger_id}: DynamoDB left {len(pending)} write(s) unprocessed")

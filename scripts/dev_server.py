from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
MAX_REQUEST_BYTES = 64 * 1024
MAX_ANSWERS_BYTES = 32 * 1024
JOB_ID_PATH = re.compile(r"^/api/jobs/([0-9a-f]{32})(/export)?$")
EXPORT_STATUS_PATH = re.compile(r"^/api/jobs/([0-9a-f]{32})/export/([0-9a-f]{64})$")
LEDGER_PATH = re.compile(r"^/api/ledgers/([a-z0-9][a-z0-9-]{0,63})/(questions|answers)$")


def _get_route(path: str) -> str | None:
    """The upstream path of an allowed GET, or None; nothing else is ever proxied."""
    job = JOB_ID_PATH.fullmatch(path)
    if job and not job.group(2):
        return f"/jobs/{job.group(1)}"
    export = EXPORT_STATUS_PATH.fullmatch(path)
    if export:
        return f"/jobs/{export.group(1)}/export/{export.group(2)}"
    ledger = LEDGER_PATH.fullmatch(path)
    if ledger and ledger.group(2) == "questions":
        return f"/ledgers/{ledger.group(1)}/questions"
    return None


def _validate_api_url(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    hostname = parsed.hostname or ""
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != hostname.lower()
        or not re.fullmatch(
            r"[a-z0-9-]+\.execute-api\.[a-z0-9-]+\.amazonaws\.com(?:\.cn)?",
            hostname.lower(),
        )
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("RESUME_EVIDENCE_API_URL must be an HTTPS API Gateway base URL")
    return value.rstrip("/")


def _signed_request(
    method: str,
    url: str,
    body: bytes | None,
    credentials: Any,
    region: str,
) -> urllib.request.Request:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    request = AWSRequest(method=method, url=url, data=body, headers=headers)
    SigV4Auth(credentials, "execute-api", region).add_auth(request)
    prepared = request.prepare()
    return urllib.request.Request(
        prepared.url,
        data=prepared.body,
        headers=dict(prepared.headers),
        method=method,
    )


class DevServerHandler(SimpleHTTPRequestHandler):
    def __init__(
        self,
        *args: Any,
        api_url: str,
        session: boto3.Session,
        region: str,
        port: int,
        **kwargs: Any,
    ) -> None:
        self.api_url = api_url
        self.session = session
        self.region = region
        self.port = port
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def end_headers(self) -> None:
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; connect-src 'self' https: blob:; style-src 'self'; "
            "script-src 'self'; img-src 'self' data:; font-src 'self'; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def _local_host_allowed(self) -> bool:
        host = self.headers.get("Host", "")
        return host in {f"localhost:{self.port}", f"127.0.0.1:{self.port}"}

    def _local_post_allowed(self) -> bool:
        origin = self.headers.get("Origin", "")
        return self._local_host_allowed() and origin in {
            f"http://localhost:{self.port}",
            f"http://127.0.0.1:{self.port}",
        }

    def _write_json(self, status: int, value: dict[str, Any]) -> None:
        body = json.dumps(value).encode("utf-8")
        self._write_response(status, body, "application/json")

    def _write_response(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self, max_bytes: int) -> bytes | None:
        if self.headers.get_content_type() != "application/json":
            self._write_json(415, {"error": "content_type_must_be_json"})
            return None
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._write_json(400, {"error": "invalid_content_length"})
            return None
        if length < 1:
            self._write_json(400, {"error": "empty_request"})
            return None
        if length > max_bytes:
            self._write_json(413, {"error": "request_too_large"})
            return None
        body = self.rfile.read(length)
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._write_json(400, {"error": "invalid_json"})
            return None
        if not isinstance(payload, dict):
            self._write_json(400, {"error": "invalid_request"})
            return None
        return body

    def _proxy_api(self, method: str, path: str, body: bytes | None) -> None:
        credentials = self.session.get_credentials()
        if credentials is None:
            self._write_json(503, {"error": "aws_credentials_unavailable"})
            return
        request = _signed_request(
            method,
            f"{self.api_url}/{path.lstrip('/')}",
            body,
            credentials.get_frozen_credentials(),
            self.region,
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                self._write_response(response.status, response.read(), "application/json")
        except urllib.error.HTTPError as error:
            self._write_response(
                error.code,
                error.read(),
                error.headers.get_content_type() if error.headers else "application/json",
            )
        except urllib.error.URLError:
            self._write_json(502, {"error": "upstream_unavailable"})

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path)
        if path.path.startswith("/api/"):
            upstream = _get_route(path.path)
            if path.query or upstream is None:
                self._write_json(404, {"error": "route_not_found"})
                return
            if not self._local_host_allowed():
                self._write_json(403, {"error": "local_origin_required"})
                return
            self._proxy_api("GET", upstream, None)
            return
        if not self._local_host_allowed():
            self.send_error(403)
            return
        super().do_GET()

    def do_POST(self) -> None:
        if not self._local_post_allowed():
            self._write_json(403, {"error": "local_origin_required"})
            return
        path = urllib.parse.urlsplit(self.path)
        if path.query:
            self._write_json(404, {"error": "route_not_found"})
            return
        if path.path == "/api/jobs":
            body = self._read_json(16 * 1024)
            if body is not None:
                self._proxy_api("POST", "/jobs", body)
            return
        ledger = LEDGER_PATH.fullmatch(path.path)
        if ledger and ledger.group(2) == "answers":
            body = self._read_json(MAX_ANSWERS_BYTES)
            if body is not None:
                self._proxy_api("POST", f"/ledgers/{ledger.group(1)}/answers", body)
            return
        match = JOB_ID_PATH.fullmatch(path.path)
        if not match or not match.group(2):
            self._write_json(404, {"error": "route_not_found"})
            return
        body = self._read_json(MAX_REQUEST_BYTES)
        if body is not None:
            self._proxy_api("POST", f"/jobs/{match.group(1)}/export", body)


def main() -> None:
    configured_url = os.environ.get("RESUME_EVIDENCE_API_URL")
    if not configured_url:
        raise RuntimeError("Set RESUME_EVIDENCE_API_URL to the deployed API base URL")
    api_url = _validate_api_url(configured_url)
    session = boto3.Session()
    if session.get_credentials() is None:
        raise RuntimeError("Configure AWS credentials locally, for example with AWS_PROFILE")
    region = os.environ.get("RESUME_EVIDENCE_REGION") or session.region_name or "us-east-1"
    port = int(os.environ.get("RESUME_EVIDENCE_UI_PORT", "5173"))
    if not 1 <= port <= 65535:
        raise ValueError("RESUME_EVIDENCE_UI_PORT must be between 1 and 65535")
    handler = partial(DevServerHandler, api_url=api_url, session=session, region=region, port=port)
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"Review UI listening at http://localhost:{port}")
        server.serve_forever()


if __name__ == "__main__":
    main()

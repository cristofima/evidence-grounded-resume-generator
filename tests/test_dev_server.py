from __future__ import annotations

import pytest
from botocore.credentials import Credentials

from scripts.dev_server import _signed_request, _validate_api_url


def test_validate_api_url_accepts_only_https_execute_api_endpoints() -> None:
    assert _validate_api_url("https://abc123.execute-api.us-east-1.amazonaws.com/prod/") == (
        "https://abc123.execute-api.us-east-1.amazonaws.com/prod"
    )
    assert _validate_api_url("https://abc.execute-api.cn-north-1.amazonaws.com.cn/prod") == (
        "https://abc.execute-api.cn-north-1.amazonaws.com.cn/prod"
    )
    for url in (
        "http://abc.execute-api.us-east-1.amazonaws.com/prod",
        "https://example.com/prod",
        "https://abc.execute-api.us-east-1.amazonaws.com.evil.example/prod",
        "https://user:secret@abc.execute-api.us-east-1.amazonaws.com/prod",
        "https://abc.execute-api.us-east-1.amazonaws.com:8443/prod",
        "https://abc.execute-api.us-east-1.amazonaws.com/prod?next=https://example.com",
    ):
        with pytest.raises(ValueError, match="HTTPS API Gateway"):
            _validate_api_url(url)


def test_signed_request_uses_execute_api_sigv4_and_preserves_json_body() -> None:
    body = b'{"company":"Example"}'
    credentials = Credentials("test-access-key", "test-secret-key", "test-session-token")

    request = _signed_request(
        "POST",
        "https://abc123.execute-api.us-east-1.amazonaws.com/prod/jobs",
        body,
        credentials,
        "us-east-1",
    )

    assert request.method == "POST"
    assert request.data == body
    assert request.headers["Content-type"] == "application/json"
    assert request.headers["X-amz-security-token"] == "test-session-token"
    assert "AWS4-HMAC-SHA256" in request.headers["Authorization"]

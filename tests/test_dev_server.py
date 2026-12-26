from __future__ import annotations

import pytest
from botocore.credentials import Credentials

from scripts.dev_server import LEDGER_PATH, _get_route, _signed_request, _validate_api_url


def test_only_job_status_export_status_and_ledger_question_reads_are_proxied() -> None:
    job_id = "a" * 32
    validation_id = "b" * 64
    assert _get_route(f"/api/jobs/{job_id}") == f"/jobs/{job_id}"
    assert _get_route(f"/api/jobs/{job_id}/export/{validation_id}") == f"/jobs/{job_id}/export/{validation_id}"
    assert _get_route("/api/ledgers/candidate-1/questions") == "/ledgers/candidate-1/questions"
    for path in (f"/api/jobs/{job_id}/export", f"/api/jobs/{job_id}/export/{validation_id}/extra",
                 f"/api/jobs/{job_id}/export/{validation_id[:-1]}",
                 "/api/ledgers/candidate-1/answers", "/api/ledgers/Candidate/questions",
                 "/api/ledgers/../questions", "/api/ledgers/candidate-1/questions/extra", "/api/ledgers/-x/questions",
                 "/api/ledgers/" + "a" * 65 + "/questions", "/api/jobs", "/api/other"):
        assert _get_route(path) is None


def test_ledger_answers_are_the_only_ledger_write_that_is_routed() -> None:
    assert LEDGER_PATH.fullmatch("/api/ledgers/candidate-1/answers")
    assert not LEDGER_PATH.fullmatch("/api/ledgers/candidate-1/answers/")
    assert not LEDGER_PATH.fullmatch("/api/ledgers/candidate-1")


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

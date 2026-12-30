"""Unit tests for the Developer Knowledge client: requests, errors and parsing.

The blocks that use it are tested in developer_docs_test.py.
"""

import json
import runpy
from pathlib import Path

import pytest

from backend.blocks.google._developer_knowledge_api import (
    UNREADABLE_REPLY,
    DeveloperKnowledgeError,
    build_filter,
    call_developer_knowledge,
    developer_docs_error,
    document_names,
    to_developer_doc,
    to_document_name,
    to_passage,
)
from backend.sdk.registry import AutoRegistry
from backend.util.exceptions import BlockExecutionError, BlockInputError
from backend.util.request import Requests

API = "https://developerknowledge.googleapis.com"


def test_provider_runs_only_on_each_users_own_key(monkeypatch: pytest.MonkeyPatch):
    # A server-wide key would pool every user's daily answer quota, so none is
    # offered even when the environment holds one.
    monkeypatch.setenv("GOOGLE_DEVELOPER_DOCS_API_KEY", "server-key-not-to-share")
    monkeypatch.setattr(AutoRegistry, "_providers", {})
    monkeypatch.setattr(AutoRegistry, "_default_credentials", [])
    monkeypatch.setattr(AutoRegistry, "_api_key_mappings", {})

    runpy.run_path(str(Path(__file__).with_name("_developer_knowledge_api.py")))

    provider = AutoRegistry.get_provider("google_developer_docs")
    assert provider is not None
    assert provider.supported_auth_types == {"api_key"}
    assert provider.default_credentials == []
    assert AutoRegistry.get_all_credentials() == []


class _Response:
    def __init__(self, status: int, body: dict | bytes, reason: str = "OK"):
        self.status = status
        self.reason = reason
        self.content = body if isinstance(body, bytes) else json.dumps(body).encode()

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


def _patch_requests(monkeypatch, response: _Response) -> list[dict]:
    calls: list[dict] = []

    async def fake_request(self, method, url, **kwargs):
        calls.append(
            {
                "method": method,
                "url": url,
                "attempts": self.retry_max_attempts,
                "trusted": self.trusted_origins,
                **kwargs,
            }
        )
        return response

    monkeypatch.setattr(Requests, "request", fake_request)
    return calls


def _google_error(status: int, message: str, reason: str = "") -> dict:
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}]
    return {
        "error": {
            "code": status,
            "message": message,
            "details": details if reason else [],
        }
    }


@pytest.mark.asyncio
async def test_call_sends_the_key_in_a_header_not_the_url(monkeypatch):
    calls = _patch_requests(monkeypatch, _Response(200, {"results": []}))

    result = await call_developer_knowledge(
        "GET", "v1/documents:searchDocumentChunks", "secret-key", params={"query": "x"}
    )

    assert result == {"results": []}
    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == f"{API}/v1/documents:searchDocumentChunks"
    assert call["headers"] == {"X-Goog-Api-Key": "secret-key"}
    assert "secret-key" not in call["url"] + json.dumps(call["params"])
    assert call["attempts"] == 3
    assert call["trusted"] == ["developerknowledge.googleapis.com"]


@pytest.mark.asyncio
async def test_call_makes_only_the_attempts_it_is_given(monkeypatch):
    calls = _patch_requests(monkeypatch, _Response(200, {"answer": {}}))
    await call_developer_knowledge(
        "POST", "v1:answerQuery", "key", body={"query": "q"}, max_attempts=1
    )
    assert [(call["json"], call["attempts"]) for call in calls] == [({"query": "q"}, 1)]


@pytest.mark.asyncio
async def test_call_reads_the_reason_from_google_errors(monkeypatch):
    _patch_requests(
        monkeypatch,
        _Response(
            400,
            _google_error(400, "API key not valid.", "API_KEY_INVALID"),
            "Bad Request",
        ),
    )
    with pytest.raises(DeveloperKnowledgeError) as exc_info:
        await call_developer_knowledge("GET", "v1/documents:batchGet", "bad-key")
    assert exc_info.value.status == 400
    assert exc_info.value.reason == "API_KEY_INVALID"
    assert exc_info.value.message == "API key not valid."


@pytest.mark.asyncio
async def test_call_survives_errors_without_a_json_body(monkeypatch):
    _patch_requests(monkeypatch, _Response(502, b"<html>oops</html>", "Bad Gateway"))
    with pytest.raises(DeveloperKnowledgeError) as exc_info:
        await call_developer_knowledge("POST", "v1:answerQuery", "key", body={})
    assert (exc_info.value.status, exc_info.value.message) == (502, "Bad Gateway")
    assert exc_info.value.reason == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("details", [None, "not a list", [None, "x", {}]])
async def test_call_keeps_the_message_when_error_details_are_malformed(
    monkeypatch, details: object
):
    _patch_requests(
        monkeypatch,
        _Response(
            403, {"error": {"message": "Forbidden.", "details": details}}, "Forbidden"
        ),
    )
    with pytest.raises(DeveloperKnowledgeError) as exc_info:
        await call_developer_knowledge("GET", "v1/documents:batchGet", "key")
    error = exc_info.value
    assert (error.status, error.message, error.reason) == (403, "Forbidden.", "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body", [b"<html>Sign in to the proxy</html>", b"", b"[]", b"null"]
)
async def test_call_refuses_a_successful_reply_that_isnt_a_json_object(
    monkeypatch, body: bytes
):
    _patch_requests(monkeypatch, _Response(200, body))
    with pytest.raises(DeveloperKnowledgeError) as exc_info:
        await call_developer_knowledge("GET", "v1/documents:batchGet", "key")
    assert (exc_info.value.status, exc_info.value.reason) == (200, UNREADABLE_REPLY)


@pytest.mark.parametrize(
    "status, reason, message, error_type, expected",
    [
        (
            400,
            "API_KEY_INVALID",
            "API key not valid.",
            BlockExecutionError,
            "rejected the API key",
        ),
        (401, "", "Unauthenticated.", BlockExecutionError, "rejected the API key"),
        (
            403,
            "API_KEY_SERVICE_BLOCKED",
            "Blocked.",
            BlockExecutionError,
            "API restrictions",
        ),
        (
            403,
            "SERVICE_DISABLED",
            "Developer Knowledge API has not been used in project 1 before",
            BlockExecutionError,
            "error 403: Developer Knowledge API has not been used",
        ),
        (
            400,
            "",
            "Invalid filter.",
            BlockInputError,
            "rejected the request: Invalid filter.",
        ),
        (
            404,
            "",
            "Document not found.",
            BlockExecutionError,
            "no such page (Document not found.)",
        ),
        (
            429,
            "RATE_LIMIT_EXCEEDED",
            "Quota exceeded.",
            BlockExecutionError,
            "is used up: Quota exceeded.",
        ),
        (
            500,
            "",
            "Internal error.",
            BlockExecutionError,
            "API error 500: Internal error.",
        ),
        (
            200,
            UNREADABLE_REPLY,
            "the reply isn't a JSON object",
            BlockExecutionError,
            "couldn't be read (HTTP 200: the reply isn't a JSON object)",
        ),
    ],
)
def test_error_messages(status, reason, message, error_type, expected):
    error = developer_docs_error(
        DeveloperKnowledgeError(status, message, reason), "block", "id"
    )
    assert type(error) is error_type
    assert expected in str(error)


def test_quota_hint_is_only_added_to_quota_errors():
    hint = "Use Search Google Developer Docs instead."
    quota = developer_docs_error(DeveloperKnowledgeError(429, "Quota."), "b", "i", hint)
    other = developer_docs_error(DeveloperKnowledgeError(500, "Boom."), "b", "i", hint)
    assert str(quota).endswith(hint)
    assert hint not in str(other)


@pytest.mark.parametrize(
    "sites, custom_filter, expected",
    [
        ([], "", ""),
        (["", "  "], " ", ""),
        (["firebase.google.com"], "", 'data_source = "firebase.google.com"'),
        (
            [
                "https://Firebase.google.com/docs/auth",
                "firebase.google.com",
                " web.dev ",
            ],
            "",
            'data_source = "firebase.google.com" OR data_source = "web.dev"',
        ),
        (
            ["https://firebase.google.com:443/docs/auth"],
            "",
            'data_source = "firebase.google.com"',
        ),
        ([], 'uri != "x"', 'uri != "x"'),
        (["web.dev"], 'uri != "x"', '(data_source = "web.dev") AND (uri != "x")'),
    ],
)
def test_build_filter(sites, custom_filter, expected):
    assert build_filter(sites, custom_filter) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (
            "documents/firebase.google.com/docs/auth",
            "documents/firebase.google.com/docs/auth",
        ),
        (
            "https://firebase.google.com/docs/auth?hl=en#setup",
            "documents/firebase.google.com/docs/auth",
        ),
        (
            "  https://Developer.Android.com/guide  ",
            "documents/developer.android.com/guide",
        ),
        (
            "docs.cloud.google.com/storage/docs",
            "documents/docs.cloud.google.com/storage/docs",
        ),
        (
            "https://developer.chrome.com/docs/extensions/",
            "documents/developer.chrome.com/docs/extensions/",
        ),
        (
            "https://firebase.google.com:443/docs/auth",
            "documents/firebase.google.com/docs/auth",
        ),
    ],
)
def test_to_document_name(value: str, expected: str):
    assert to_document_name(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        # A quote would close the data_source string and rewrite the filter.
        'web.dev" OR data_source = "example.com',
        "web dev",
        "https://[::1/docs",
        "https:///docs/auth",
    ],
)
def test_sites_and_links_must_be_plain_host_names(value: str):
    with pytest.raises(ValueError, match="isn't a host name or a link"):
        build_filter([value], "")
    with pytest.raises(ValueError, match="isn't a host name or a link"):
        to_document_name(value)


def test_to_passage_maps_every_field():
    passage = to_passage(
        {
            "parent": "documents/web.dev/vitals",
            "id": "chunk_0",
            "content": "LCP measures loading.",
            "relevanceScore": 0.92,
            "document": {
                "name": "documents/web.dev/vitals",
                "uri": "https://web.dev/vitals",
                "title": "Web Vitals",
                "dataSource": "web.dev",
                "updateTime": "2026-09-01T00:00:00Z",
            },
        }
    )
    assert passage.model_dump() == {
        "document_name": "documents/web.dev/vitals",
        "title": "Web Vitals",
        "url": "https://web.dev/vitals",
        "content": "LCP measures loading.",
        "relevance_score": 0.92,
        "site": "web.dev",
        "updated_at": "2026-09-01T00:00:00Z",
    }


def test_to_passage_falls_back_to_the_document_name():
    passage = to_passage(
        {"content": "Text", "document": {"name": "documents/web.dev/a", "title": "A"}}
    )
    assert passage.document_name == "documents/web.dev/a"
    assert (passage.title, passage.url, passage.relevance_score) == ("A", None, None)

    bare = to_passage({})
    assert (bare.document_name, bare.content) == ("", "")


def test_document_names_are_unique_and_keep_the_passages_order():
    passages = [
        to_passage({"parent": name})
        for name in ["documents/b", "documents/a", "documents/b"]
    ]
    passages.append(to_passage({}))
    assert document_names(passages) == ["documents/b", "documents/a"]


def test_to_developer_doc_maps_every_field():
    doc = to_developer_doc(
        {
            "name": "documents/web.dev/vitals",
            "uri": "https://web.dev/vitals",
            "title": "Web Vitals",
            "description": "Quality signals",
            "content": "# Web Vitals",
            "dataSource": "web.dev",
            "updateTime": "2026-09-01T00:00:00Z",
            "contentLengthBytes": 12,
        }
    )
    assert doc.model_dump() == {
        "name": "documents/web.dev/vitals",
        "title": "Web Vitals",
        "url": "https://web.dev/vitals",
        "description": "Quality signals",
        "content": "# Web Vitals",
        "site": "web.dev",
        "updated_at": "2026-09-01T00:00:00Z",
    }

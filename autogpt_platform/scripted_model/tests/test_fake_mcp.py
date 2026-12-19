"""The fake MCP server, spoken to over HTTP the way the platform's client
speaks to it: each era's handshake, the tools and how they fail, the calls
list, and TLS."""

import http.client
import json
import re
import ssl
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
from scripted_model.fake_mcp import (
    FAILURE,
    LARGE_SCHEMA_TOOL,
    LEGACY_VERSION,
    LONG_DESCRIPTION_TOOL,
    MODERN_VERSION,
    PROJECTS,
    PROJECTS_POSITION,
    PROJECTS_TOOL,
    SERVER_NAMES,
    UNAVAILABLE,
)
from scripted_model.tls import make_certificates

TOOL_NAMES = ["add", "fail", "unavailable", "hang_up"]


class Reply:
    def __init__(self, status: int, headers: http.client.HTTPMessage, data: bytes):
        self.status = status
        self.headers = headers
        self.text = data.decode()
        self.json: Any = json.loads(data) if data.startswith(b"{") else None

    @property
    def result(self) -> Any:
        return self.json["result"]


def send(
    url: str,
    path: str,
    message: dict | None,
    headers: dict[str, str] | None = None,
    method: str = "POST",
    context: ssl.SSLContext | None = None,
) -> Reply:
    parsed = urlparse(url)
    assert parsed.hostname and parsed.port
    connection = (
        http.client.HTTPSConnection(
            parsed.hostname, parsed.port, timeout=10, context=context
        )
        if context
        else http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
    )
    try:
        body = None if message is None else json.dumps(message).encode()
        connection.request(
            method,
            path,
            body=body,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        response = connection.getresponse()
        return Reply(response.status, response.headers, response.read())
    finally:
        connection.close()


def modern(
    method: str, params: dict | None = None, version: str = MODERN_VERSION
) -> tuple[dict, dict[str, str]]:
    """A request as the platform's client sends a 2026-07-28 server one."""
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": {
            **(params or {}),
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": version,
                "io.modelcontextprotocol/clientInfo": {"name": "test"},
                "io.modelcontextprotocol/clientCapabilities": {},
            },
        },
    }
    headers = {"MCP-Protocol-Version": version, "Mcp-Method": method}
    if method == "tools/call":
        headers["Mcp-Name"] = str((params or {}).get("name"))
    return message, headers


def legacy(method: str, params: dict | None = None, notify: bool = False) -> dict:
    message: dict = {"jsonrpc": "2.0", "method": method}
    if not notify:
        message["id"] = 1
    if params is not None:
        message["params"] = params
    return message


def calls(scripted_model, key: str) -> list[dict]:
    reply = send(scripted_model.url, f"/__mcp__/calls?key={key}", None, method="GET")
    assert reply.status == 200
    return reply.json["calls"]


def test_a_modern_server_answers_the_stateless_revision(scripted_model):
    path = "/mcp/modern/stateless"

    discovered = send(scripted_model.url, path, *modern("server/discover"))
    listed = send(scripted_model.url, path, *modern("tools/list"))
    added = send(
        scripted_model.url,
        path,
        *modern("tools/call", {"name": "add", "arguments": {"a": 19, "b": 23}}),
    )

    assert discovered.status == 200
    assert discovered.result["supportedVersions"] == [MODERN_VERSION]
    assert discovered.result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == (
        SERVER_NAMES["modern"]
    )
    assert [tool["name"] for tool in listed.result["tools"]] == TOOL_NAMES
    assert added.result["content"] == [{"type": "text", "text": "42"}]
    assert added.result["isError"] is False
    assert added.result["resultType"] == "complete"
    assert [
        (c["era"], c["http"], c["method"], c["tool"], c["arguments"], c["outcome"])
        for c in calls(scripted_model, "stateless")
    ] == [
        ("modern", "POST", "server/discover", None, None, "result"),
        ("modern", "POST", "tools/list", None, None, "result"),
        ("modern", "POST", "tools/call", "add", {"a": 19, "b": 23}, "result"),
    ]
    assert {c["protocol_version"] for c in calls(scripted_model, "stateless")} == {
        MODERN_VERSION
    }


@pytest.mark.parametrize(
    "change, status, code",
    [
        (lambda m, h: m["params"].pop("_meta"), 400, -32602),
        (
            lambda m, h: m["params"]["_meta"].update(
                {"io.modelcontextprotocol/protocolVersion": "2099-01-01"}
            ),
            400,
            -32022,
        ),
        (lambda m, h: h.pop("Mcp-Method"), 400, -32020),
        (lambda m, h: h.update({"MCP-Protocol-Version": "2025-03-26"}), 400, -32020),
        (lambda m, h: m.update({"method": "initialize"}), 404, -32601),
    ],
    ids=[
        "no-meta",
        "unknown-version",
        "no-method-header",
        "wrong-version-header",
        "legacy-method",
    ],
)
def test_a_modern_server_refuses_a_request_that_breaks_the_revisions_rules(
    scripted_model, change, status, code
):
    message, headers = modern("tools/list")
    change(message, headers)
    if message["method"] == "initialize":
        headers["Mcp-Method"] = "initialize"

    reply = send(scripted_model.url, "/mcp/modern/rules", message, headers)

    assert (reply.status, reply.json["error"]["code"]) == (status, code)


def test_a_tool_call_must_name_its_tool_in_a_header(scripted_model):
    message, headers = modern("tools/call", {"name": "add", "arguments": {}})
    headers["Mcp-Name"] = "fail"

    reply = send(scripted_model.url, "/mcp/modern/named", message, headers)

    assert (reply.status, reply.json["error"]["code"]) == (400, -32020)


def test_an_unsupported_version_is_answered_with_the_supported_ones(scripted_model):
    reply = send(
        scripted_model.url,
        "/mcp/modern/versions",
        *modern("server/discover", version="2099-01-01"),
    )

    assert reply.json["error"]["data"] == {
        "supported": [MODERN_VERSION],
        "requested": "2099-01-01",
    }


def test_a_legacy_server_works_in_sessions(scripted_model):
    path = "/mcp/legacy/sessions"
    # The client's first question, which tells it the server is legacy.
    probe = send(scripted_model.url, path, *modern("server/discover"))
    started = send(
        scripted_model.url,
        path,
        legacy("initialize", {"protocolVersion": LEGACY_VERSION, "capabilities": {}}),
    )
    session = {"Mcp-Session-Id": started.headers["Mcp-Session-Id"]}
    initialized = send(
        scripted_model.url,
        path,
        legacy("notifications/initialized", notify=True),
        session,
    )
    listed = send(scripted_model.url, path, legacy("tools/list"), session)
    outside = send(scripted_model.url, path, legacy("tools/list"))
    added = send(
        scripted_model.url,
        path,
        legacy("tools/call", {"name": "add", "arguments": {"a": 2.5, "b": 3}}),
        session,
    )
    ended = send(scripted_model.url, path, None, session, method="DELETE")
    after = send(scripted_model.url, path, legacy("tools/list"), session)
    again = send(scripted_model.url, path, None, session, method="DELETE")

    assert (probe.status, probe.text) == (
        400,
        "Bad Request: No valid session ID provided",
    )
    assert started.result["protocolVersion"] == LEGACY_VERSION
    assert started.result["serverInfo"]["name"] == SERVER_NAMES["legacy"]
    assert initialized.status == 202
    assert [tool["name"] for tool in listed.result["tools"]] == TOOL_NAMES
    assert outside.status == 400
    assert added.result == {
        "content": [{"type": "text", "text": "5.5"}],
        "isError": False,
    }
    assert (ended.status, after.status, again.status) == (200, 400, 404)
    recorded = calls(scripted_model, "sessions")
    assert [(c["http"], c["method"], c["outcome"]) for c in recorded] == [
        ("POST", "server/discover", "no session"),
        ("POST", "initialize", "result"),
        ("POST", "notifications/initialized", "accepted"),
        ("POST", "tools/list", "result"),
        ("POST", "tools/list", "no session"),
        ("POST", "tools/call", "result"),
        ("DELETE", None, "session ended"),
        ("POST", "tools/list", "no session"),
        ("DELETE", None, "unknown session"),
    ]
    assert [c["session"] for c in recorded][3] == session["Mcp-Session-Id"]


@pytest.mark.parametrize("era", ["modern", "legacy"])
def test_the_failing_tools_fail_as_their_names_say(scripted_model, era):
    path = f"/mcp/{era}/failing-{era}"
    session: dict[str, str] = {}
    if era == "legacy":
        started = send(scripted_model.url, path, legacy("initialize", {}))
        session = {"Mcp-Session-Id": started.headers["Mcp-Session-Id"]}

    def call(tool: str, arguments: dict | None = None) -> Reply:
        params = {"name": tool, "arguments": arguments or {}}
        if era == "modern":
            return send(scripted_model.url, path, *modern("tools/call", params))
        return send(scripted_model.url, path, legacy("tools/call", params), session)

    failed = call("fail")
    unavailable = call("unavailable")
    with pytest.raises(http.client.RemoteDisconnected):
        call("hang_up")
    # It hangs up on that call alone, and add refuses what isn't a number.
    still_there = call("add", {"a": 1, "b": 2})
    not_numbers = call("add", {"a": "1", "b": True})

    assert failed.status == 200
    assert failed.result["isError"] is True
    assert failed.result["content"] == [{"type": "text", "text": FAILURE}]
    assert (unavailable.status, unavailable.text) == (503, UNAVAILABLE)
    assert still_there.result["content"] == [{"type": "text", "text": "3"}]
    assert not_numbers.result["isError"] is True
    assert [c["outcome"] for c in calls(scripted_model, f"failing-{era}")][-5:] == [
        "tool error",
        "unavailable",
        "hung up",
        "result",
        "tool error",
    ]


@pytest.mark.parametrize("era", ["modern", "legacy"])
def test_a_catalog_key_lists_as_many_tools_as_higgsfield(scripted_model, era):
    path = f"/mcp/{era}/catalog-{era}"
    session: dict[str, str] = {}
    if era == "legacy":
        started = send(scripted_model.url, path, legacy("initialize", {}))
        session = {"Mcp-Session-Id": started.headers["Mcp-Session-Id"]}

    def request(method: str, params: dict | None = None) -> Reply:
        if era == "modern":
            return send(scripted_model.url, path, *modern(method, params))
        return send(scripted_model.url, path, legacy(method, params), session)

    listed = request("tools/list")
    projects = request("tools/call", {"name": PROJECTS_TOOL, "arguments": {}})
    generated = request("tools/call", {"name": "gpu_jobs", "arguments": {}})
    elsewhere = send(
        scripted_model.url,
        "/mcp/modern/plain",
        *modern("tools/call", {"name": "gpu_jobs", "arguments": {}}),
    )

    tools = listed.result["tools"]
    names = [tool["name"] for tool in tools]
    assert len(set(names)) == len(names) == 275
    assert names[:4] == TOOL_NAMES
    assert names.index(PROJECTS_TOOL) + 1 == PROJECTS_POSITION
    schemas = {tool["name"]: len(json.dumps(tool["inputSchema"])) for tool in tools}
    assert max(schemas, key=lambda name: schemas[name]) == LARGE_SCHEMA_TOOL
    assert 40_000 < schemas[LARGE_SCHEMA_TOOL] < 45_000
    longest = max(tools, key=lambda tool: len(tool["description"]))
    assert longest["name"] == LONG_DESCRIPTION_TOOL
    assert 6_000 < len(longest["description"]) < 8_000
    assert json.loads(projects.result["content"][0]["text"]) == {"projects": PROJECTS}
    assert generated.result["content"] == [{"type": "text", "text": "ran gpu_jobs"}]
    assert elsewhere.result["isError"] is True
    [listing] = [
        c
        for c in calls(scripted_model, f"catalog-{era}")
        if c["method"] == "tools/list"
    ]
    assert listing["bytes"] == len(listed.text.encode()) > 600_000


def test_each_key_lists_only_its_own_calls(scripted_model):
    send(scripted_model.url, "/mcp/modern/first", *modern("tools/list"))
    send(scripted_model.url, "/mcp/legacy/second", legacy("initialize", {}))

    assert [c["method"] for c in calls(scripted_model, "first")] == ["tools/list"]
    assert [c["method"] for c in calls(scripted_model, "second")] == ["initialize"]
    assert calls(scripted_model, "neither") == []
    unnamed = send(scripted_model.url, "/__mcp__/calls", None, method="GET")
    assert unnamed.status == 400
    nowhere = send(scripted_model.url, "/mcp/modern/", *modern("tools/list"))
    assert nowhere.status == 404


def test_a_key_that_ends_like_a_model_route_still_reaches_the_fake(scripted_model):
    reply = send(scripted_model.url, "/mcp/modern/messages", *modern("tools/list"))

    assert [tool["name"] for tool in reply.result["tools"]] == TOOL_NAMES


def test_the_fakes_answer_over_tls_to_a_client_that_trusts_the_authority(
    scripted_model, tmp_path: Path
):
    ca_dir = tmp_path / "ca"
    twin = scripted_model.server.secure_twin(
        0, make_certificates(ca_dir, ["localhost", "127.0.0.1"])
    )
    thread = threading.Thread(target=twin.serve_forever, daemon=True)
    thread.start()
    url = f"https://127.0.0.1:{twin.server_address[1]}"
    try:
        trusting = ssl.create_default_context(capath=str(ca_dir))
        # Python 3.13's default, and the backend image's Python.
        trusting.verify_flags |= ssl.VERIFY_X509_STRICT
        reply = send(url, "/mcp/modern/secure", *modern("tools/list"), context=trusting)
        with pytest.raises(ssl.SSLCertVerificationError):
            send(
                url,
                "/mcp/modern/secure",
                *modern("tools/list"),
                context=ssl.create_default_context(),
            )
    finally:
        twin.shutdown()
        twin.server_close()
        thread.join(timeout=5)

    assert [tool["name"] for tool in reply.result["tools"]] == TOOL_NAMES
    # One fake behind both ports: the calls list is shared, and says which.
    send(scripted_model.url, "/mcp/modern/secure", *modern("tools/list"))
    assert [(c["tls"], c["outcome"]) for c in calls(scripted_model, "secure")] == [
        (True, "result"),
        (False, "result"),
    ]
    assert [path.suffix for path in ca_dir.iterdir()] == [".0"]


def test_a_new_authority_takes_the_place_of_an_older_one(tmp_path: Path):
    make_certificates(tmp_path, ["localhost"])
    first = {path.name for path in tmp_path.iterdir()}
    make_certificates(tmp_path, ["localhost"])
    second = {path.name for path in tmp_path.iterdir()}

    assert len(first) == len(second) == 1
    assert first != second


# A system authority's hashed name, as in /etc/ssl/certs, and any other file.
@pytest.mark.parametrize("name", ["9d04f354.0", "README"])
def test_a_directory_holding_files_it_did_not_write_is_refused_unchanged(
    tmp_path: Path, name: str
):
    make_certificates(tmp_path, ["localhost"])
    (tmp_path / name).write_bytes(b"-----BEGIN CERTIFICATE-----\n")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(RuntimeError, match=f"didn't write \\({re.escape(name)}\\)"):
        make_certificates(tmp_path, ["localhost"])

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before

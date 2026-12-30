"""Every action of the company and contact blocks, run as a workflow runs them,
against a stand-in that answers as HubSpot does."""

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from backend.blocks._base import Block, BlockError
from backend.blocks.hubspot import _search, company, contact
from backend.blocks.hubspot._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.hubspot.company import HubSpotCompanyBlock
from backend.blocks.hubspot.contact import HubSpotContactBlock
from backend.data.execution import ExecutionContext

API = "https://api.hubapi.com/crm/v3/objects"


class _Answer:
    def __init__(self, body: dict[str, Any]) -> None:
        self._body = json.dumps(body)

    def json(self) -> dict[str, Any]:
        return json.loads(self._body)


class _HubSpot:
    """Keeps records by type and ID, and finds them by an equal property."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, dict[str, Any]]] = {
            "companies": {},
            "contacts": {},
        }

    def add(self, kind: str, properties: dict[str, Any]) -> dict[str, Any]:
        record_id = str(100 + len(self.records[kind]))
        self.records[kind][record_id] = dict(properties)
        return {"id": record_id, "properties": dict(properties)}

    async def post(self, url: str, *, headers: dict, json: dict) -> _Answer:
        self._signed_in(headers)
        kind, *action = url.removeprefix(f"{API}/").split("/")
        if not action:
            return _Answer(self.add(kind, json["properties"]))
        assert action == ["search"]
        [[wanted]] = [group["filters"] for group in json["filterGroups"]]
        assert wanted["operator"] == "EQ" and wanted["value"].strip()
        found = [
            {"id": record_id, "properties": properties}
            for record_id, properties in self.records[kind].items()
            if properties.get(wanted["propertyName"]) == wanted["value"]
        ]
        return _Answer({"total": len(found), "results": found})

    async def patch(self, url: str, *, headers: dict, json: dict) -> _Answer:
        self._signed_in(headers)
        kind, record_id = url.removeprefix(f"{API}/").split("/")
        self.records[kind][record_id].update(json["properties"])
        return _Answer({"id": record_id, "properties": self.records[kind][record_id]})

    def _signed_in(self, headers: dict) -> None:
        assert headers["Authorization"] == TEST_CREDENTIALS.auth_header()


@pytest.fixture
def hubspot(monkeypatch: pytest.MonkeyPatch) -> _HubSpot:
    server = _HubSpot()
    for module in (_search, company, contact):
        monkeypatch.setattr(module, "Requests", lambda: server)
    return server


# The block, its type in HubSpot, what a record is looked up by, and its output.
COMPANY = (HubSpotCompanyBlock, "companies", {"domain": "acme.com"}, "company")
CONTACT = (HubSpotContactBlock, "contacts", {"email": "ada@acme.com"}, "contact")
both_blocks = pytest.mark.parametrize(
    "block, kind, key, output", [COMPANY, CONTACT], ids=["company", "contact"]
)


@both_blocks
async def test_create_returns_the_new_record(hubspot, block, kind, key, output):
    outputs = await _outputs(block(), operation="create", **{f"{output}_data": key})

    assert outputs == {
        output: {"id": "100", "properties": key},
        "status": "created",
    }
    assert hubspot.records[kind] == {"100": key}


@both_blocks
async def test_get_is_the_default_and_returns_the_record(
    hubspot, block, kind, key, output
):
    hubspot.add(kind, {prop: "someone-else" for prop in key})
    record = hubspot.add(kind, key)

    assert await _outputs(block(), **key) == {output: record, "status": "retrieved"}


@both_blocks
async def test_update_changes_the_record_it_finds(hubspot, block, kind, key, output):
    hubspot.add(kind, {prop: "someone-else" for prop in key})
    hubspot.add(kind, key)

    outputs = await _outputs(
        block(), operation="update", **key, **{f"{output}_data": {"phone": "555"}}
    )

    updated = {**key, "phone": "555"}
    assert outputs == {
        output: {"id": "101", "properties": updated},
        "status": "updated",
    }
    assert hubspot.records[kind]["101"] == updated
    assert "phone" not in hubspot.records[kind]["100"]


@both_blocks
@pytest.mark.parametrize("operation", ["get", "update"])
async def test_a_record_hubspot_does_not_have_is_reported_not_found(
    hubspot, block, kind, key, output, operation
):
    outputs = await _outputs(
        block(), operation=operation, **key, **{f"{output}_data": {"phone": "555"}}
    )

    assert outputs == {output: {}, "status": f"{output}_not_found"}
    assert hubspot.records[kind] == {}


@both_blocks
@pytest.mark.parametrize("operation", ["get", "update"])
@pytest.mark.parametrize("blank", ["", "  "])
async def test_a_lookup_without_a_value_says_what_to_set(
    hubspot, block, kind, key, output, operation, blank
):
    [prop] = key

    with pytest.raises(BlockError, match=f"Set {prop} "):
        await _outputs(block(), operation=operation, **{prop: blank})


async def _outputs(block: Block, **inputs: Any) -> dict[str, Any]:
    """What a workflow gets from the block: an output it doesn't declare fails."""
    run: AsyncIterator[tuple[str, Any]] = block.execute(
        {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
        credentials=TEST_CREDENTIALS,
        execution_context=ExecutionContext(user_id="user", graph_exec_id="run"),
    )
    return {name: value async for name, value in run}

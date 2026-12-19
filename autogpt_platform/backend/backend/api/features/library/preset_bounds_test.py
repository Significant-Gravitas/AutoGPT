"""A preset's stored inputs, and its page size, are bounded.

`LibraryAgentPreset` reads stored rows through `LibraryAgentPresetCreatable`,
so the bound lives at the write rather than on that model. The page size is
capped in the database layer, so every caller is covered rather than one route.
"""

import logging
import sys
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import fastapi
import prisma.models
import pytest
import sentry_sdk
from fastapi.testclient import TestClient
from sentry_sdk.integrations.asyncio import AsyncioIntegration

from backend.api.features.library import db as library_db
from backend.api.features.library.db import (
    MAX_PRESET_DESCRIPTION_LENGTH,
    MAX_PRESET_INPUT_BYTES,
    MAX_PRESET_INPUT_VALUES,
    MAX_PRESET_NAME_LENGTH,
    MAX_PRESETS_PER_PAGE,
    check_preset_text,
    create_preset,
    list_presets,
    preset_input_rows,
    update_preset,
)
from backend.api.features.library.model import LibraryAgentPresetCreatable
from backend.data.graph import GRAPH_TEXT_MAX_LENGTHS
from backend.data.includes import MAX_NODE_INPUT_OUTPUT_FETCH
from backend.util import metrics
from backend.util.exceptions import InvalidInputError
from backend.util.logging_test_helpers import CapturingTransport

_SECRET_TEXT = "the-users-own-essay"


@pytest.mark.parametrize(
    "inputs, expected",
    [
        ({"essay": "x" * (MAX_PRESET_INPUT_BYTES + 1)}, "bytes"),
        ({"config": [[]] * MAX_PRESET_INPUT_VALUES}, "values"),
        ({"config": [0] * MAX_PRESET_INPUT_VALUES}, "values"),
        # A name is not checked against the graph's, and an encoder drops a key
        # starting with _sa; the wide integer is what reaches such an encoder.
        (
            {"config": {"_sa_padding": [0] * MAX_PRESET_INPUT_VALUES, "n": 2**64 + 1}},
            "values",
        ),
        # Exactly one value over: the list the check measures, the input's own
        # list, and its items. An off-by-one bound would take this.
        ({"config": [[]] * (MAX_PRESET_INPUT_VALUES - 1)}, "values"),
        # Two names a control character apart: sanitizing the mapping would fold
        # them into one key and measure one value, while both rows are stored.
        ({"essay\x01": "x" * MAX_PRESET_INPUT_BYTES, "essay": 0}, "bytes"),
    ],
    ids=[
        "bytes",
        "values",
        "plain values",
        "a name the encoder drops, past what dumps can write",
        "one value over",
        "two names a control character apart",
    ],
)
def test_inputs_over_a_payload_bound_are_refused(inputs: dict, expected: str):
    with pytest.raises(InvalidInputError, match=expected):
        preset_input_rows(inputs, user_id="user-1")


_OVER_THE_BOUNDS = [
    (
        {"essay": _SECRET_TEXT * (MAX_PRESET_INPUT_BYTES // len(_SECRET_TEXT) + 1)},
        "bytes",
    ),
    ({"config": [_SECRET_TEXT] * MAX_PRESET_INPUT_VALUES}, "values"),
]


@pytest.mark.parametrize("inputs, unit", _OVER_THE_BOUNDS, ids=["bytes", "values"])
def test_a_refusal_is_logged_for_sentry(caplog, inputs: dict, unit: str):
    """Sentry's logging integration raises an event at ERROR and above, so a
    refusal below that level reaches nobody. The sizes identify the hit; the
    inputs are the user's and never go."""
    with caplog.at_level(logging.DEBUG, logger=library_db.__name__):
        with pytest.raises(InvalidInputError):
            preset_input_rows(inputs, user_id="user-1")

    records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(records) == 1
    record = records[0]
    assert record.levelno == logging.ERROR
    assert f"over the {unit} bound" in record.getMessage()
    fields = vars(record)["json_fields"]
    assert fields["user_id"] == "user-1"
    assert fields["limit"] < fields["measured"]
    assert _SECRET_TEXT not in str(vars(record))


@pytest.fixture
def sentry(monkeypatch: pytest.MonkeyPatch):
    """What a live client built from `sentry_init()`'s own options would send."""
    calls: list[dict] = []
    with monkeypatch.context() as during_init:
        during_init.setattr(metrics, "_sentry_init", lambda **kw: calls.append(kw))
        during_init.setattr(
            metrics.settings.secrets, "sentry_dsn", "https://key@o1.ingest.sentry.io/1"
        )
        during_init.delitem(sys.modules, "pytest")
        during_init.delenv("PYTEST_CURRENT_TEST", raising=False)
        metrics.sentry_init()
    [options] = calls
    # The profiler's sampler thread outlives the client, and the asyncio
    # integration patches the session's shared loop; neither carries a request.
    options["profile_session_sample_rate"] = 0.0
    options["integrations"] = [
        integration
        for integration in options["integrations"]
        if not isinstance(integration, AsyncioIntegration)
    ]
    transport = CapturingTransport()
    client = sentry_sdk.Client(**options, transport=transport)
    monkeypatch.setattr(sentry_sdk.get_global_scope(), "client", client)
    with sentry_sdk.isolation_scope() as scope:
        # Breadcrumbs left by earlier tests would otherwise ride along.
        scope.clear_breadcrumbs()
        yield transport
    client.close()


def test_a_refusal_inside_a_request_carries_no_request_content(sentry, caplog):
    """A request-scoped integration attaches the request body to every event the
    request raises, which `send_default_pii` does not gate and no scrubber of
    ours removes, and a partial update is measured on the inputs it merges rather
    than on the body it sent, so a refused body can be small enough to attach."""
    app = fastapi.FastAPI()

    @app.patch("/presets/{preset_id}")
    def update(preset_id: str, body: dict):
        stored = {"config": [[]] * (MAX_PRESET_INPUT_VALUES + 1)}
        library_db.check_preset_inputs({**stored, **body}, user_id="user-1")

    with caplog.at_level(logging.DEBUG, logger=library_db.__name__):
        with TestClient(app, raise_server_exceptions=True) as client:
            with pytest.raises(InvalidInputError):
                client.patch("/presets/p-1", json={"note": _SECRET_TEXT})

    [event] = [e for e in sentry.events if e.get("logentry")]
    assert "over the values bound" in event["logentry"]["message"]
    assert event["extra"]["json_fields"]["user_id"] == "user-1"
    assert event["user"] == {"id": "user-1"}
    assert set(event.get("request", {})) <= {"headers", "method", "url"}
    assert _SECRET_TEXT not in str(event)


def test_inputs_at_the_value_bound_are_accepted():
    # The inputs object and the list are values too.
    rows = preset_input_rows(
        {"config": [[]] * (MAX_PRESET_INPUT_VALUES - 2)}, user_id="user-1"
    )

    assert len(rows) == 1


def test_an_integer_wider_than_the_encoder_writes_is_stored():
    """`SafeJson` writes an integer of any width, so the bound reads it too
    rather than refusing the save with an error of its own."""
    rows = preset_input_rows({"config": {"n": 2**64 + 1}}, user_id="user-1")

    assert len(rows) == 1


def test_an_input_exactly_on_the_byte_bound_is_accepted():
    """One input of `cap - 12` characters is exactly `cap` bytes as an object:
    its braces, its quoted name, the colon and the quoted value. One more byte
    is refused, so the bound is where it has always been."""
    assert (
        len(
            preset_input_rows(
                {"essay": "x" * (MAX_PRESET_INPUT_BYTES - 12)}, user_id="user-1"
            )
        )
        == 1
    )

    with pytest.raises(InvalidInputError, match="bytes"):
        preset_input_rows(
            {"essay": "x" * (MAX_PRESET_INPUT_BYTES - 11)}, user_id="user-1"
        )


def test_one_input_under_the_payload_bound_is_accepted():
    rows = preset_input_rows(
        {"essay": "x" * (MAX_PRESET_INPUT_BYTES // 2)}, user_id="user-1"
    )

    assert len(rows) == 1


@pytest.mark.parametrize(
    "field_name, max_length",
    [
        ("name", MAX_PRESET_NAME_LENGTH),
        ("description", MAX_PRESET_DESCRIPTION_LENGTH),
    ],
)
def test_preset_text_over_the_bound_is_refused(field_name: str, max_length: int):
    over = {field_name: "x" * (max_length + 1)}
    at = {field_name: "x" * max_length}

    with pytest.raises(InvalidInputError, match=f"Preset {field_name} is too long"):
        check_preset_text(over.get("name"), over.get("description"))
    check_preset_text(at.get("name"), at.get("description"))


def test_preset_text_may_be_absent():
    check_preset_text(None, None)


@pytest.mark.parametrize(
    "preset_field, graph_field",
    [("name", "name"), ("description", "description")],
)
def test_a_preset_accepts_whatever_its_graph_can_carry(
    preset_field: str, graph_field: str
):
    """`save_as_preset` and the legacy-trigger migration name a preset after
    its graph, so a bound below the graph's would refuse a graph that saves."""
    preset_bound = {
        "name": MAX_PRESET_NAME_LENGTH,
        "description": MAX_PRESET_DESCRIPTION_LENGTH,
    }[preset_field]
    graph_bound = GRAPH_TEXT_MAX_LENGTHS[graph_field]

    assert preset_bound >= graph_bound
    at_the_graph_bound = {preset_field: "x" * graph_bound}
    check_preset_text(
        at_the_graph_bound.get("name"), at_the_graph_bound.get("description")
    )


@pytest.mark.asyncio
async def test_creating_a_preset_refuses_an_oversized_name():
    """The check is at the write, not only in the helper it calls."""
    preset = LibraryAgentPresetCreatable(
        graph_id="g-1",
        graph_version=1,
        inputs={},
        credentials={},
        name="x" * (MAX_PRESET_NAME_LENGTH + 1),
        description="",
    )

    # Refused before the first query, so no oversized row can reach the
    # database on any caller's path.
    with pytest.raises(InvalidInputError, match="Preset name is too long"):
        await create_preset("user-1", preset)


class _ReachedTheCountCheck(Exception):
    pass


@pytest.mark.asyncio
async def test_creating_a_preset_named_after_a_long_graph_is_accepted(mocker):
    mocker.patch(
        "backend.api.features.library.db.check_preset_count",
        side_effect=_ReachedTheCountCheck,
    )
    preset = LibraryAgentPresetCreatable(
        graph_id="g-1",
        graph_version=1,
        inputs={},
        credentials={},
        name="x" * GRAPH_TEXT_MAX_LENGTHS["name"],
        description="y" * GRAPH_TEXT_MAX_LENGTHS["description"],
    )

    # The count check is the next step, so reaching it means the text passed.
    with pytest.raises(_ReachedTheCountCheck):
        await create_preset("user-1", preset)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inputs, expected, refusals_logged",
    [
        (
            {f"in_{i}": i for i in range(MAX_NODE_INPUT_OUTPUT_FETCH + 1)},
            "inputs and credentials together",
            0,
        ),
        ({"essay": "x" * (MAX_PRESET_INPUT_BYTES + 1)}, "inputs hold at most", 1),
        ({"config": [[]] * MAX_PRESET_INPUT_VALUES}, "values", 1),
    ],
    ids=["too many", "too large", "too many values"],
)
async def test_updating_a_preset_refuses_oversized_inputs(
    mocker, caplog, inputs: dict, expected: str, refusals_logged: int
):
    """The update path writes the same rows, so it carries the same bound."""
    mocker.patch(
        "backend.api.features.library.db.get_preset",
        new=mocker.AsyncMock(
            return_value=mocker.MagicMock(name="preset", expert_id=None)
        ),
    )
    mocker.patch("backend.api.features.library.db.transaction", new=_fake_transaction())
    # The stored-row count the merged update path reads under its row lock,
    # before it builds the new rows; under the read cap, so the refusal below
    # is the input bound rather than that check.
    row_client = mocker.AsyncMock()
    row_client.count.return_value = 1
    mocker.patch.object(
        prisma.models.AgentNodeExecutionInputOutput, "prisma", return_value=row_client
    )

    with caplog.at_level(logging.DEBUG, logger=library_db.__name__):
        with pytest.raises(InvalidInputError, match=expected):
            await update_preset(
                user_id="user-1", preset_id="p-1", inputs=inputs, credentials={}
            )

    row_client.delete_many.assert_not_called()
    # The payload bounds reach Sentry naming this caller's user; the named-input
    # count is a different bound and logs nothing.
    refused = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [vars(r)["json_fields"]["user_id"] for r in refused] == (
        ["user-1"] * refusals_logged
    )


def _fake_transaction():
    """`update_preset` wraps its writes in `transaction()`; this keeps the test
    off a real connection, which would poison the pool for later tests."""

    @asynccontextmanager
    async def _tx():
        yield AsyncMock()

    return _tx


@pytest.mark.asyncio
async def test_the_listing_refuses_a_page_bigger_than_its_rows_allow():
    with pytest.raises(InvalidInputError, match="At most 100 presets per page"):
        await list_presets(user_id="user-1", page=1, page_size=MAX_PRESETS_PER_PAGE + 1)

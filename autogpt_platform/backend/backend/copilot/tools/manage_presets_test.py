"""Tests for the preset-management tools (list / update / delete)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.tools.manage_presets import (
    DeletePresetTool,
    ListPresetsTool,
    PresetDeletedResponse,
    PresetListResponse,
    PresetUpdatedResponse,
    UpdatePresetTool,
)
from backend.copilot.tools.models import ErrorResponse
from backend.util.exceptions import (
    InvalidInputError,
    MissingConfigError,
    NotFoundError,
    WebhookRegistrationError,
)

from ._test_data import make_session

_USER = "test-user-presets"
_PATH = "backend.copilot.tools.manage_presets"
_SCOPE_PATH = "backend.copilot.tools.external_scope"


@pytest.fixture
def session():
    return make_session(_USER)


def _preset(
    *,
    id="preset-1",
    name="My Preset",
    is_active=True,
    webhook=True,
    expert_id=None,
    organization_id=None,
    team_id=None,
):
    preset = MagicMock()
    preset.id = id
    preset.name = name
    preset.description = "desc"
    preset.graph_id = "graph-1"
    preset.graph_version = 1
    preset.is_active = is_active
    preset.webhook_id = "wh-1" if webhook else None
    preset.inputs = {"repo": "owner/repo"}
    preset.credentials = {}
    preset.expert_id = expert_id
    preset.organization_id = organization_id
    preset.team_id = team_id
    preset.webhook = (
        MagicMock(url="https://x/ingress", provider="github") if webhook else None
    )
    return preset


# ---- list_presets ----


@pytest.mark.asyncio
async def test_list_no_auth(session):
    result = await ListPresetsTool()._execute(user_id=None, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "auth_required"


@pytest.mark.asyncio
async def test_list_empty(session):
    ldb = MagicMock()
    ldb.list_presets = AsyncMock(
        return_value=MagicMock(presets=[], pagination=MagicMock(total_items=0))
    )
    with patch(f"{_PATH}.library_db", return_value=ldb):
        result = await ListPresetsTool()._execute(user_id=_USER, session=session)
    assert isinstance(result, PresetListResponse)
    assert result.presets == []


@pytest.mark.asyncio
async def test_list_populated_with_graph_filter(session):
    ldb = MagicMock()
    ldb.get_library_agent_id_in_tenant = AsyncMock(return_value="lib-1")
    ldb.list_presets = AsyncMock(
        return_value=MagicMock(presets=[_preset()], pagination=MagicMock(total_items=1))
    )
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_SCOPE_PATH}.library_db", return_value=ldb),
    ):
        result = await ListPresetsTool()._execute(
            user_id=_USER, session=session, graph_id="graph-1"
        )
    assert isinstance(result, PresetListResponse)
    assert len(result.presets) == 1
    assert result.total_count == 1
    assert result.presets[0].webhook_url == "https://x/ingress"
    assert ldb.list_presets.await_args.kwargs["graph_id"] == "graph-1"


@pytest.mark.parametrize("graph_id", ["graph-9", "", "   "])
@pytest.mark.asyncio
async def test_list_by_a_graph_id_not_in_the_library_is_an_error(session, graph_id):
    """A graph_id filter naming no workflow in the library is graph_not_found,
    not an empty list; an empty one names none either, and only omitting it
    lists every preset."""
    ldb = MagicMock()
    ldb.get_library_agent_id_in_tenant = AsyncMock(return_value=None)
    ldb.list_presets = AsyncMock()
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_SCOPE_PATH}.library_db", return_value=ldb),
    ):
        result = await ListPresetsTool()._execute(
            user_id=_USER, session=session, graph_id=graph_id
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "graph_not_found"
    ldb.list_presets.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_truncation_hint_when_more_than_one_page(session):
    first_page = [_preset(id=f"preset-{i}") for i in range(100)]
    ldb = MagicMock()
    ldb.list_presets = AsyncMock(
        return_value=MagicMock(
            presets=first_page,
            pagination=MagicMock(total_items=101),
        )
    )
    with patch(f"{_PATH}.library_db", return_value=ldb):
        result = await ListPresetsTool()._execute(user_id=_USER, session=session)
    assert isinstance(result, PresetListResponse)
    assert result.total_count == 101
    assert len(result.presets) == 100
    assert "101" in result.message and "1-100" in result.message


@pytest.mark.asyncio
async def test_list_second_page_is_exactly_scoped_to_current_expert():
    session = make_session(_USER, expert_id="expert-a")
    second_page = [
        *[_preset(id=f"a-{i}", expert_id="expert-a") for i in range(100, 110)],
        _preset(id="b-leak", expert_id="expert-b"),
    ]
    ldb = MagicMock()
    ldb.list_presets = AsyncMock(
        return_value=MagicMock(
            presets=second_page, pagination=MagicMock(total_items=110)
        )
    )

    with patch(f"{_PATH}.library_db", return_value=ldb):
        result = await ListPresetsTool()._execute(
            user_id=_USER, session=session, page=2, page_size=100
        )

    assert isinstance(result, PresetListResponse)
    assert result.total_count == 110
    assert result.page == 2
    assert result.page_size == 100
    assert [preset.id for preset in result.presets] == [
        f"a-{i}" for i in range(100, 110)
    ]
    assert all(not preset.id.startswith("b-") for preset in result.presets)
    ldb.list_presets.assert_awaited_once_with(
        user_id=_USER,
        page=2,
        page_size=100,
        graph_id=None,
        expert_id="expert-a",
        filter_by_expert=True,
        organization_id=session.organization_id,
        team_id=session.team_id,
        enforce_team_scope=True,
    )


@pytest.mark.parametrize(("page", "page_size"), [(0, 100), (1, 0), (1, 101)])
@pytest.mark.asyncio
async def test_list_rejects_unsafe_pagination(session, page, page_size):
    result = await ListPresetsTool()._execute(
        user_id=_USER, session=session, page=page, page_size=page_size
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "invalid_pagination"


@pytest.mark.asyncio
async def test_list_resolves_library_agent_id(session):
    ldb = MagicMock()
    ldb.get_library_agent = AsyncMock(
        return_value=MagicMock(
            graph_id="graph-xyz",
            organization_id=session.organization_id,
            team_id=session.team_id,
        )
    )
    ldb.list_presets = AsyncMock(
        return_value=MagicMock(presets=[], pagination=MagicMock(total_items=0))
    )
    with patch(f"{_PATH}.library_db", return_value=ldb):
        await ListPresetsTool()._execute(
            user_id=_USER, session=session, library_agent_id="lib-1"
        )
    assert ldb.list_presets.await_args.kwargs["graph_id"] == "graph-xyz"


@pytest.mark.parametrize(
    ("session_expert_id", "expected_id"),
    [(None, "autopilot"), ("expert-a", "preset-a"), ("expert-b", "preset-b")],
)
@pytest.mark.asyncio
async def test_list_only_returns_current_persona_scope(session_expert_id, expected_id):
    scoped_session = make_session(_USER, expert_id=session_expert_id)
    ldb = MagicMock()
    ldb.list_presets = AsyncMock(
        return_value=MagicMock(
            presets=[
                _preset(id="autopilot", expert_id=None),
                _preset(id="preset-a", expert_id="expert-a"),
                _preset(id="preset-b", expert_id="expert-b"),
            ],
            pagination=MagicMock(total_items=1),
        )
    )

    with patch(f"{_PATH}.library_db", return_value=ldb):
        result = await ListPresetsTool()._execute(user_id=_USER, session=scoped_session)

    assert isinstance(result, PresetListResponse)
    assert result.total_count == 1
    assert [preset.id for preset in result.presets] == [expected_id]


# ---- update_preset ----


@pytest.mark.asyncio
async def test_update_missing_preset_id(session):
    result = await UpdatePresetTool()._execute(user_id=_USER, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_argument"


@pytest.mark.asyncio
async def test_update_rename_validates_preset_scope(session):
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock(return_value=_preset(name="Renamed"))
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset())
    with (
        patch(f"{_PATH}.triggers_db", return_value=tdb),
        patch(f"{_PATH}.library_db", return_value=ldb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER, session=session, preset_id="preset-1", name="Renamed"
        )
    assert isinstance(result, PresetUpdatedResponse)
    assert result.name == "Renamed"
    ldb.get_preset.assert_awaited_once_with(
        user_id=_USER,
        preset_id="preset-1",
        organization_id=session.organization_id,
        team_id=session.team_id,
        enforce_team_scope=True,
    )
    assert tdb.update_triggered_preset.await_args.kwargs["inputs"] is None


@pytest.mark.asyncio
async def test_update_rename_with_an_empty_description_keeps_it(session):
    """A model that fills every field sends description="" on a rename; that
    must not clear the preset's description now that update_preset can."""
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock(return_value=_preset(name="Renamed"))
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset())
    with (
        patch(f"{_PATH}.triggers_db", return_value=tdb),
        patch(f"{_PATH}.library_db", return_value=ldb),
    ):
        await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            name="Renamed",
            description="",
        )
    assert tdb.update_triggered_preset.await_args.kwargs["description"] is None


@pytest.mark.asyncio
async def test_update_pause(session):
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock(return_value=_preset(is_active=False))
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset())
    with (
        patch(f"{_PATH}.triggers_db", return_value=tdb),
        patch(f"{_PATH}.library_db", return_value=ldb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER, session=session, preset_id="preset-1", is_active=False
        )
    assert isinstance(result, PresetUpdatedResponse)
    assert result.is_active is False
    assert tdb.update_triggered_preset.await_args.kwargs["is_active"] is False


def _triggered_preset_db(inputs):
    """A preset whose trigger config is nested under a mask key, plus the two
    db handles UpdatePresetTool reaches through."""
    current = _preset()
    current.inputs = inputs
    current.credentials = {"github": MagicMock()}
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=current)
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock(return_value=_preset())
    return current, ldb, tdb


@pytest.mark.asyncio
async def test_update_trigger_config_merges_into_trigger_mask(session):
    """`trigger_config` is merged into the nested `_node_input_mask_` sub-dict,
    not at the top level, so the reconfiguration reaches the trigger."""
    current, ldb, tdb = _triggered_preset_db(
        {"_node_input_mask_abc": {"repo": "owner/repo", "events": ["push"]}}
    )
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            trigger_config={"events": ["push", "pull_request"]},
        )
    kwargs = tdb.update_triggered_preset.await_args.kwargs
    assert kwargs["inputs"] == {
        "_node_input_mask_abc": {
            "repo": "owner/repo",
            "events": ["push", "pull_request"],
        },
    }
    assert kwargs["credentials"] == current.credentials


@pytest.mark.asyncio
async def test_update_graph_inputs_stay_out_of_the_trigger_mask(session):
    """A triggered preset's own graph inputs are editable, and must land beside
    the mask rather than inside it — inside, the graph input never changes and
    the key pollutes the trigger config."""
    _, ldb, tdb = _triggered_preset_db(
        {"topic": "weather", "_node_input_mask_abc": {"repo": "owner/repo"}}
    )
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            inputs={"topic": "sports"},
        )
    assert tdb.update_triggered_preset.await_args.kwargs["inputs"] == {
        "topic": "sports",
        "_node_input_mask_abc": {"repo": "owner/repo"},
    }


@pytest.mark.asyncio
async def test_a_graph_input_named_like_the_mask_is_not_taken_for_it(session):
    """Only an object under the prefix is the trigger config, as the backend
    reads it; a string there is a graph input and is left as it is."""
    _, ldb, tdb = _triggered_preset_db(
        {"_node_input_mask_note": "hello", "_node_input_mask_abc": {"repo": "a/b"}}
    )
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            trigger_config={"events": ["push"]},
        )
    assert tdb.update_triggered_preset.await_args.kwargs["inputs"] == {
        "_node_input_mask_note": "hello",
        "_node_input_mask_abc": {"repo": "a/b", "events": ["push"]},
    }


@pytest.mark.asyncio
async def test_update_graph_inputs_and_trigger_config_in_one_call(session):
    """Both arguments in one call take different paths through the same merge;
    folding either into the other would leave the tests above green."""
    _, ldb, tdb = _triggered_preset_db(
        {"topic": "weather", "_node_input_mask_abc": {"repo": "owner/repo"}}
    )
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            inputs={"topic": "sports"},
            trigger_config={"events": ["push"]},
        )
    assert tdb.update_triggered_preset.await_args.kwargs["inputs"] == {
        "topic": "sports",
        "_node_input_mask_abc": {"repo": "owner/repo", "events": ["push"]},
    }


@pytest.mark.asyncio
async def test_update_trigger_config_on_a_flat_preset_is_stored_nested(session):
    """A flat triggered preset the boot backfill has not converted yet takes a
    trigger_config edit, through the real update_triggered_preset, and is saved
    with its config under the mask as delivery would read it."""
    from backend.api.features.library import triggers

    current, ldb, _ = _triggered_preset_db({"repo": "owner/repo"})
    trigger_node = MagicMock(id="abc-123")
    graph = MagicMock(webhook_input_node=trigger_node, organization_id="o", team_id="t")
    tdb = MagicMock(update_triggered_preset=triggers.update_triggered_preset)
    update = AsyncMock(return_value=_preset())
    tp = "backend.api.features.library.triggers"
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
        patch(f"{tp}.db.get_preset", new=AsyncMock(return_value=current)),
        patch(f"{tp}.get_graph", new=AsyncMock(return_value=graph)),
        patch(f"{tp}.make_node_credentials_input_map", return_value={}),
        patch(f"{tp}.validate_and_construct_node_execution_input", new=AsyncMock()),
        patch(f"{tp}.resolve_member_tenancy", new=AsyncMock(return_value=("o", "t"))),
        patch(
            f"{tp}.setup_webhook_for_block",
            new=AsyncMock(return_value=(MagicMock(id="wh-1"), None)),
        ),
        patch(f"{tp}.db.update_preset", new=update),
        patch(
            f"{tp}.db.replace_preset_webhook",
            new=AsyncMock(return_value=(_preset(), None)),
        ),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            trigger_config={"events": ["push"]},
        )
    assert isinstance(result, PresetUpdatedResponse)
    assert update.await_args.kwargs["inputs"] == {
        "_node_input_mask_abc": {"repo": "owner/repo", "events": ["push"]}
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger_config", [None, {"events": ["push"]}])
async def test_graph_inputs_on_a_flat_trigger_are_refused(session, trigger_config):
    """As the trigger view refuses them: with no mask yet, every stored input is
    trigger config, so new graph inputs would land inside it."""
    _, ldb, tdb = _triggered_preset_db({"repo": "owner/repo"})
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            inputs={"topic": "weather"},
            trigger_config=trigger_config,
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_update_failed"
    tdb.update_triggered_preset.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_trigger_config_without_a_trigger_is_rejected(session):
    current, ldb, tdb = _triggered_preset_db({"topic": "weather"})
    current.webhook_id = None
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            trigger_config={"repo": "owner/repo"},
        )
    assert isinstance(result, ErrorResponse)
    tdb.update_triggered_preset.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_reconfigure_preset_not_found(session):
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=None)
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=MagicMock()),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER, session=session, preset_id="missing", inputs={"x": 1}
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_not_found"


@pytest.mark.asyncio
async def test_update_not_found_from_shared_fn(session):
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock(side_effect=NotFoundError("gone"))
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset())
    with (
        patch(f"{_PATH}.triggers_db", return_value=tdb),
        patch(f"{_PATH}.library_db", return_value=ldb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER, session=session, preset_id="missing", name="X"
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_not_found"


@pytest.mark.asyncio
async def test_update_webhook_rejected(session):
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset())
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock(side_effect=InvalidInputError("no events"))
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            trigger_config={"events": []},
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_update_failed"
    assert "no events" in result.message


@pytest.mark.parametrize(
    ("session_expert_id", "target_expert_id"),
    [
        (None, "expert-a"),
        ("expert-a", None),
        ("expert-a", "expert-b"),
        ("expert-b", "expert-a"),
    ],
)
@pytest.mark.asyncio
async def test_update_refuses_cross_persona_preset(session_expert_id, target_expert_id):
    scoped_session = make_session(_USER, expert_id=session_expert_id)
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset(expert_id=target_expert_id))
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock()

    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER,
            session=scoped_session,
            preset_id="foreign-preset",
            name="Stolen",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_not_found"
    tdb.update_triggered_preset.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_allows_same_expert_preset():
    scoped_session = make_session(_USER, expert_id="expert-a")
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset(expert_id="expert-a"))
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock(
        return_value=_preset(name="Renamed", expert_id="expert-a")
    )

    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER,
            session=scoped_session,
            preset_id="preset-a",
            name="Renamed",
        )

    assert isinstance(result, PresetUpdatedResponse)
    tdb.update_triggered_preset.assert_awaited_once()


# ---- delete_preset ----


@pytest.mark.asyncio
async def test_delete_missing_preset_id(session):
    result = await DeletePresetTool()._execute(user_id=_USER, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_argument"


@pytest.mark.asyncio
async def test_delete_not_found(session):
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=None)
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=MagicMock()),
    ):
        result = await DeletePresetTool()._execute(
            user_id=_USER, session=session, preset_id="missing"
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_not_found"


@pytest.mark.asyncio
async def test_delete_success(session):
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset(name="ToDelete"))
    tdb = MagicMock()
    tdb.delete_preset_with_webhook_cleanup = AsyncMock()
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await DeletePresetTool()._execute(
            user_id=_USER, session=session, preset_id="preset-1"
        )
    assert isinstance(result, PresetDeletedResponse)
    assert result.name == "ToDelete"
    tdb.delete_preset_with_webhook_cleanup.assert_awaited_once()


@pytest.mark.parametrize(
    ("session_expert_id", "target_expert_id"),
    [
        (None, "expert-a"),
        ("expert-a", None),
        ("expert-a", "expert-b"),
        ("expert-b", "expert-a"),
    ],
)
@pytest.mark.asyncio
async def test_delete_refuses_cross_persona_preset(session_expert_id, target_expert_id):
    scoped_session = make_session(_USER, expert_id=session_expert_id)
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset(expert_id=target_expert_id))
    tdb = MagicMock()
    tdb.delete_preset_with_webhook_cleanup = AsyncMock()

    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await DeletePresetTool()._execute(
            user_id=_USER,
            session=scoped_session,
            preset_id="foreign-preset",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_not_found"
    tdb.delete_preset_with_webhook_cleanup.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_allows_same_expert_preset():
    scoped_session = make_session(_USER, expert_id="expert-a")
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(
        return_value=_preset(name="Expert A preset", expert_id="expert-a")
    )
    tdb = MagicMock()
    tdb.delete_preset_with_webhook_cleanup = AsyncMock()

    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await DeletePresetTool()._execute(
            user_id=_USER,
            session=scoped_session,
            preset_id="preset-a",
        )

    assert isinstance(result, PresetDeletedResponse)
    tdb.delete_preset_with_webhook_cleanup.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_no_auth(session):
    result = await UpdatePresetTool()._execute(user_id=None, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "auth_required"


@pytest.mark.asyncio
async def test_delete_no_auth(session):
    result = await DeletePresetTool()._execute(user_id=None, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "auth_required"


@pytest.mark.asyncio
async def test_update_webhook_registration_error(session):
    """A provider webhook failure during reconfigure surfaces as a clean
    preset_update_failed, not an unhandled tool error."""
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset())
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock(
        side_effect=WebhookRegistrationError("provider refused")
    )
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            trigger_config={"repo": "x"},
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_update_failed"
    assert "provider refused" in result.message


@pytest.mark.asyncio
async def test_update_expert_workspace_unavailable(session):
    ldb = MagicMock()
    ldb.get_preset = AsyncMock(return_value=_preset())
    tdb = MagicMock()
    tdb.update_triggered_preset = AsyncMock(
        side_effect=MissingConfigError(
            "Your expert workspace is still being set up. Try again shortly."
        )
    )
    with (
        patch(f"{_PATH}.library_db", return_value=ldb),
        patch(f"{_PATH}.triggers_db", return_value=tdb),
    ):
        result = await UpdatePresetTool()._execute(
            user_id=_USER,
            session=session,
            preset_id="preset-1",
            trigger_config={"repo": "x"},
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_update_failed"
    assert "still being set up" in result.message

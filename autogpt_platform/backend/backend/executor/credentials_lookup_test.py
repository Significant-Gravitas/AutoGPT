"""Validating a run loads the user's credential store once, however many nodes
and credential ids the graph carries, and a load that fails is a failed
lookup, not a key the run can't use."""

import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture

from backend.blocks._base import Block
from backend.blocks.exa.websets import ExaCreateWebsetBlock
from backend.blocks.github.issues import GithubCommentBlock
from backend.blocks.tavily.search import TavilySearchBlock
from backend.data.graph import GraphModel, Node
from backend.data.model import APIKeyCredentials
from backend.executor.schedule_skip_diagnosis import diagnose_invalid_run
from backend.executor.utils import (
    CRED_ERR_NOT_AVAILABLE_PREFIX,
    CRED_ERR_UNKNOWN_PREFIX,
    _construct_starting_node_execution_input,
    _run_credentials,
    _validate_node_input_credentials,
    validate_and_construct_node_execution_input,
)
from backend.integrations.credentials_store import exa_credentials
from backend.util.exceptions import GraphValidationError
from backend.util.service import HTTPServerError

STORED = APIKeyCredentials(
    id="user-tavily-key",
    provider="tavily",
    api_key=SecretStr("key"),
    title="Tavily",
)


@pytest.mark.asyncio
async def test_one_store_load_covers_every_node(mocker: MockerFixture):
    store = _patch_store(mocker, AsyncMock(return_value=[STORED]))
    ids = [STORED.id if i % 2 else f"unknown-{i}" for i in range(200)]

    errors, _ = await _validate_node_input_credentials(_graph(ids), "user-a")

    store.get_all_creds.assert_awaited_once_with("user-a")
    assert sorted(errors) == sorted(f"node-{i}" for i in range(0, 200, 2))
    assert errors["node-0"]["credentials"] == f"{CRED_ERR_UNKNOWN_PREFIX}unknown-0"


@pytest.mark.asyncio
async def test_a_failed_load_is_not_retried_per_node(mocker: MockerFixture):
    store = _patch_store(mocker, AsyncMock(side_effect=RuntimeError("store down")))

    errors, _ = await _validate_node_input_credentials(
        _graph([STORED.id] * 50), "user-a"
    )

    store.get_all_creds.assert_awaited_once()
    assert len(errors) == 50
    assert all(
        e["credentials"] == f"{CRED_ERR_NOT_AVAILABLE_PREFIX} store down"
        for e in errors.values()
    )


@pytest.mark.parametrize(
    "failure",
    [
        ConnectionError("the database manager is unreachable"),
        HTTPServerError(503, "the database manager is rolling out"),
    ],
    ids=["connection", "rpc"],
)
@pytest.mark.asyncio
async def test_a_store_that_cannot_be_read_is_a_failed_lookup(
    mocker: MockerFixture, failure: Exception
):
    """The store, or the call to it, fails: no key is known to be unusable,
    and the error says so in a field rather than in its text. Its message
    and node errors are what a manual run has always got."""
    _patch_store(mocker, AsyncMock(side_effect=failure))

    raised = await _validation_error(mocker, _graph([STORED.id]))

    assert raised.credentials_lookup_failed
    assert raised.message == "Workflow validation failed: 1 issues on 1 nodes"
    assert raised.node_errors == {
        "node-0": {"credentials": f"{CRED_ERR_NOT_AVAILABLE_PREFIX} {failure}"}
    }


@pytest.mark.parametrize(
    "failure",
    [
        ConnectionError("the database manager is unreachable"),
        HTTPServerError(503, "the database manager is rolling out"),
    ],
    ids=["connection", "rpc"],
)
@pytest.mark.asyncio
async def test_a_shared_connection_that_cannot_be_read_is_a_failed_lookup(
    mocker: MockerFixture, failure: Exception
):
    """The person's own store answered without it, and looking it up among
    the team's and the organization's connections failed: a failed lookup
    too, so a scheduled run isn't skipped as if the key were unusable."""
    _patch_store(mocker, AsyncMock(return_value=[]))
    _patch_shared_lookup(mocker, AsyncMock(side_effect=failure))

    raised = await _validation_error(
        mocker, _graph([STORED.id]), organization_id="org-1"
    )

    assert raised.credentials_lookup_failed
    assert raised.node_errors == {
        "node-0": {"credentials": f"{CRED_ERR_NOT_AVAILABLE_PREFIX} {failure}"}
    }


@pytest.mark.asyncio
async def test_a_shared_connection_is_looked_up_once_however_many_nodes_name_it(
    mocker: MockerFixture,
):
    _patch_store(mocker, AsyncMock(return_value=[]))
    lookup = _patch_shared_lookup(
        mocker, AsyncMock(return_value=MagicMock(credentials=STORED))
    )

    errors, _ = await _validate_node_input_credentials(
        _graph([STORED.id] * 5),
        "user-a",
        user_credentials=_run_credentials("user-a", "org-1"),
    )

    assert dict(errors) == {}
    lookup.assert_awaited_once_with("user-a", "org-1", STORED.id)


@pytest.mark.asyncio
async def test_a_failed_shared_lookup_is_not_retried_per_node(mocker: MockerFixture):
    """A lookup of a team's or the organization's connection that raised is
    shared by every node naming it, as a failed load of the person's own
    store is: an outage costs one call, not one per node."""
    _patch_store(mocker, AsyncMock(return_value=[]))
    lookup = _patch_shared_lookup(
        mocker, AsyncMock(side_effect=ConnectionError("database manager down"))
    )
    credentials = _run_credentials("user-a", "org-1")

    errors, _ = await _validate_node_input_credentials(
        _graph([STORED.id] * 5), "user-a", user_credentials=credentials
    )

    lookup.assert_awaited_once_with("user-a", "org-1", STORED.id)
    assert credentials.failed
    assert len(errors) == 5
    assert all(
        e["credentials"] == f"{CRED_ERR_NOT_AVAILABLE_PREFIX} database manager down"
        for e in errors.values()
    )


@pytest.mark.asyncio
async def test_a_runs_credentials_are_validated_in_its_organization(
    mocker: MockerFixture,
):
    """Validating a new run looks up the team's and the organization's
    connections in the run's organization, so one its starter may use there
    doesn't read as unknown."""
    db = MagicMock(
        get_graph=AsyncMock(return_value=MagicMock()),
        validate_graph_execution_permissions=AsyncMock(),
    )
    # Whichever way the process reaches the database.
    mocker.patch("backend.executor.utils.graph_db", db)
    mocker.patch(
        "backend.executor.utils.get_database_manager_async_client", return_value=db
    )
    mocker.patch("backend.executor.utils._check_run_input_size")
    construct = mocker.patch(
        "backend.executor.utils._construct_starting_node_execution_input",
        AsyncMock(return_value=([], set())),
    )

    await validate_and_construct_node_execution_input(
        "graph-1", "user-a", {}, organization_id="org-1"
    )

    assert construct.await_args.kwargs["organization_id"] == "org-1"


@pytest.mark.parametrize("key", ["expired", "a platform key refused"])
@pytest.mark.asyncio
async def test_a_key_from_a_store_that_answered_is_no_failed_lookup(
    mocker: MockerFixture, key: str
):
    """An expired key, and the platform's key on a block that refuses it, are
    keys the run can't use, from a store that answered: their schedule is
    still skipped and its owner told (``key_unusable``)."""
    if key == "expired":
        expired = APIKeyCredentials(
            id="cred-1",
            provider="github",
            api_key=SecretStr("k"),
            title="GitHub key",
            expires_at=int(time.time()) - 60,
        )
        _patch_store(mocker, AsyncMock(return_value=[expired]))
        mocker.patch(
            "backend.executor.utils._user_timezone",
            new=AsyncMock(return_value="UTC"),
        )
        node = Node(
            block_id=GithubCommentBlock().id,
            input_default={
                "credentials": {"id": "cred-1", "provider": "github", "type": "api_key"}
            },
        )
        graph = MagicMock(nodes=[node], links=[])
    else:
        _patch_store(mocker, AsyncMock(return_value=[exa_credentials]))
        graph = _graph(
            [exa_credentials.id], block=ExaCreateWebsetBlock(), provider="exa"
        )

    raised = await _validation_error(mocker, graph)

    assert not raised.credentials_lookup_failed
    [errors] = raised.node_errors.values()
    assert errors["credentials"].startswith(CRED_ERR_NOT_AVAILABLE_PREFIX)
    assert diagnose_invalid_run(raised).problem == "key_unusable"


async def _validation_error(
    mocker: MockerFixture, graph: MagicMock, organization_id: str | None = None
) -> GraphValidationError:
    """What validating a run of *graph* raises, its structural checks passing."""
    mocker.patch.object(GraphModel, "validate_graph_get_errors", return_value={})
    with pytest.raises(GraphValidationError) as raised:
        await _construct_starting_node_execution_input(
            graph, "user-a", {}, organization_id=organization_id
        )
    return raised.value


def _patch_shared_lookup(mocker: MockerFixture, lookup: AsyncMock) -> AsyncMock:
    """*lookup* answers for the team's and the organization's connections,
    whichever way the process reaches the database."""
    mocker.patch(
        "backend.executor.run_credentials.shared_credential_access_db",
        return_value=MagicMock(get_usable_shared_credential=lookup),
    )
    return lookup


def _patch_store(mocker: MockerFixture, get_all_creds: AsyncMock) -> MagicMock:
    store = MagicMock()
    store.get_all_creds = get_all_creds
    store.scoped.return_value = store
    mocker.patch(
        "backend.executor.utils.get_integration_credentials_store",
        return_value=store,
    )
    return store


def _graph(
    credential_ids: list[str], block: Block | None = None, provider: str = "tavily"
) -> MagicMock:
    block = block or TavilySearchBlock()
    nodes = []
    for i, credentials_id in enumerate(credential_ids):
        node = MagicMock()
        node.id = f"node-{i}"
        node.credentials_optional = False
        node.block = block
        node.input_default = {
            "credentials": {
                "id": credentials_id,
                "provider": provider,
                "type": "api_key",
                "title": provider.title(),
            }
        }
        nodes.append(node)
    return MagicMock(nodes=nodes)


@pytest.mark.asyncio
async def test_a_run_left_to_the_steps_keeps_an_optional_steps_own_key(
    mocker: MockerFixture,
):
    """A required and an optional step share a field and its saved key, and
    the run sends no key for it: the optional step runs on its own key
    instead of being skipped as if it had none."""
    _patch_store(mocker, AsyncMock(return_value=[STORED]))

    _, _, masks, skipped = await _validate_shared_field_run(mocker, STORED.id)

    assert masks == {"optional": {"credentials": _saved_tavily_key(STORED.id)}}
    assert skipped == set()


@pytest.mark.asyncio
async def test_a_deleted_key_on_an_optional_step_skips_it_in_a_run_left_to_the_steps(
    mocker: MockerFixture,
):
    """An optional step whose own key was deleted is skipped, as on a run that
    passes no masks, rather than failing the whole run."""
    _patch_store(mocker, AsyncMock(return_value=[STORED]))
    warning = mocker.patch("backend.executor.utils.logger.warning")

    _, _, masks, skipped = await _validate_shared_field_run(mocker, "deleted-key")

    assert masks == {}
    assert skipped == {"optional"}
    assert "deleted-key" in warning.call_args.args[0]


@pytest.mark.asyncio
async def test_a_deleted_key_on_a_required_step_still_fails_a_run_left_to_the_steps(
    mocker: MockerFixture,
):
    _patch_store(mocker, AsyncMock(return_value=[STORED]))

    with pytest.raises(GraphValidationError) as raised:
        await _validate_shared_field_run(mocker, STORED.id, required_key="deleted-key")

    assert raised.value.node_errors == {
        "required": {"credentials": f"{CRED_ERR_UNKNOWN_PREFIX}deleted-key"}
    }


@pytest.mark.asyncio
async def test_a_shared_key_still_fills_an_optional_step(mocker: MockerFixture):
    other = STORED.model_copy(update={"id": "other-tavily-key"})
    _patch_store(mocker, AsyncMock(return_value=[STORED, other]))
    shared = {"id": other.id, "provider": "tavily", "type": "api_key"}

    _, _, masks, skipped = await _validate_shared_field_run(
        mocker, STORED.id, credentials_inputs={"tavily_api_key_credentials": shared}
    )

    assert masks["optional"]["credentials"]["id"] == other.id
    assert masks["required"]["credentials"]["id"] == other.id
    assert skipped == set()


def _saved_tavily_key(credentials_id: str) -> dict:
    return {
        "id": credentials_id,
        "provider": "tavily",
        "type": "api_key",
        "title": "Tavily",
    }


async def _validate_shared_field_run(
    mocker: MockerFixture,
    optional_key: str,
    credentials_inputs: dict | None = None,
    required_key: str = STORED.id,
):
    """Validate a run of a workflow whose required and optional Tavily steps
    share one field, each with its own saved key."""
    from datetime import datetime, timezone

    from backend.data.graph import NodeModel
    from backend.data.model import CredentialsMetaInput

    def step(node_id: str, credentials_id: str, **metadata) -> NodeModel:
        return NodeModel(
            id=node_id,
            block_id=TavilySearchBlock().id,
            input_default={
                "query": "hi",
                "credentials": _saved_tavily_key(credentials_id),
            },
            metadata=metadata,
            graph_id="shared-field",
            graph_version=1,
        )

    graph = GraphModel(
        id="shared-field",
        version=1,
        name="Shared field",
        description="",
        user_id="user-a",
        created_at=datetime.now(timezone.utc),
        nodes=[
            step("required", required_key),
            step("optional", optional_key, credentials_optional=True),
        ],
        links=[],
    )
    assert graph.credentials_input_schema["required"] == ["tavily_api_key_credentials"]
    db = MagicMock(
        get_graph=AsyncMock(return_value=graph),
        validate_graph_execution_permissions=AsyncMock(),
    )
    mocker.patch("backend.executor.utils.graph_db", db)
    mocker.patch(
        "backend.executor.utils.get_database_manager_async_client", return_value=db
    )
    mocker.patch.object(GraphModel, "validate_graph_get_errors", return_value={})
    return await validate_and_construct_node_execution_input(
        "shared-field",
        "user-a",
        {},
        graph_credentials_inputs={
            key: CredentialsMetaInput.model_validate(value)
            for key, value in (credentials_inputs or {}).items()
        },
    )

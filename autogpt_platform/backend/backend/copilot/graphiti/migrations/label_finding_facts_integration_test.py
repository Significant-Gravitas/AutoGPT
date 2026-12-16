"""The finding-fact label against a live FalkorDB: a fact that came only from
the assistant's own replies (``finding_`` episodes) is recalled as an
unconfirmed inference once the migration has run, and stays one until the
user states it; a fact a user's turn also stated is recalled as before.

Facts go in through graphiti's real ``add_episode`` (only the LLM boundary is
scripted, see ``recall_integration_fixtures.py``) and are read back through
warm context and ``memory_search``.

Run with FalkorDB reachable (see ``graphiti/conftest.py``)::

    poetry run pytest -m integration \\
        backend/copilot/graphiti/migrations/label_finding_facts_integration_test.py
"""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import cast

import pytest
from graphiti_core import Graphiti
from graphiti_core.graphiti import AddEpisodeResults

from backend.copilot.dream import ratification
from backend.copilot.dream.ratification import run_ratification_pass
from backend.copilot.graphiti import context, ingest
from backend.copilot.graphiti.falkordb_driver import AutoGPTFalkorDriver
from backend.copilot.graphiti.recall_integration_fixtures import (
    ALICE,
    BOB,
    CAROL,
    BuildClient,
    Fact,
    capture_spawned_tasks,
    edge_properties,
    ingest_facts,
    patch_recall_boundaries,
)
from backend.copilot.graphiti.scope import MemoryScope
from backend.copilot.model import ChatSession
from backend.copilot.tools import graphiti_search
from backend.copilot.tools.models import MemorySearchResponse

from . import label_finding_facts

_TAG = "Unconfirmed inference (tentative): "
# A tentative fact from a user's own turn, which no finding touched.
_PROPOSAL: Fact = ("Dana", "Atlas", "Dana reviews Atlas")


@pytest.fixture(autouse=True)
def boundaries(mocker, scope_graph, stub_graphiti_client):
    patch_recall_boundaries(mocker, scope_graph[0], stub_graphiti_client)


@pytest.fixture
def hit_tasks(mocker) -> list[asyncio.Task]:
    return capture_spawned_tasks(mocker)


async def _seed(
    driver: AutoGPTFalkorDriver, scope: MemoryScope, build: BuildClient
) -> dict[str, str]:
    """``ALICE`` from a finding alone, ``BOB`` from a finding and a user's
    turn, ``CAROL`` from a user's turn alone and ``_PROPOSAL`` tentative from
    another: each fact's uuid by sentence, and each source episode's under
    ``"finding"`` and ``"turn"``."""
    finding, edges = await ingest_facts(driver, scope, build, [ALICE, BOB])
    await driver.execute_query(
        "MATCH (ep:Episodic {uuid: $uuid}) "
        "SET ep.name = 'finding_s-1', "
        "ep.source_description = 'Assistant finding in session s-1'",
        uuid=finding,
    )
    turn, user_edges = await ingest_facts(
        driver, scope, build, [CAROL], session_id="s-1"
    )
    # graphiti records a restatement by adding the turn to the fact's episodes.
    await driver.execute_query(
        "MATCH ()-[e:RELATES_TO {uuid: $uuid}]->() "
        "SET e.episodes = e.episodes + [$turn]",
        uuid=edges[BOB[2]],
        turn=turn,
    )
    _, proposed = await ingest_facts(
        driver, scope, build, [_PROPOSAL], status="tentative", session_id="s-2"
    )
    return {**edges, **user_edges, **proposed, "finding": finding, "turn": turn}


async def _warm_lines(scope: MemoryScope) -> list[str]:
    """Warm context's fact lines for an Atlas question, after its hit hook
    ran. The episodes it also shows hold the same sentences."""
    warm = await context._fetch(scope, "Atlas")
    await asyncio.gather(*context._pending_hit_tasks)
    assert warm is not None and "</FACTS>" in warm
    facts = warm.split("<FACTS>")[1].split("</FACTS>")[0]
    return [line.strip() for line in facts.splitlines() if line.strip()]


def _line(lines: list[str], sentence: str) -> str:
    [found] = [line for line in lines if sentence in line]
    return found


async def _status(driver: AutoGPTFalkorDriver, uuid: str) -> str:
    return (await edge_properties(driver, uuid))["status"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_finding_only_fact_is_recalled_as_an_inference(
    scope_graph, stub_graphiti_client, hit_tasks
) -> None:
    driver, scope = scope_graph
    facts = await _seed(driver, scope, stub_graphiti_client)
    mixed_before = await edge_properties(driver, facts[BOB[2]])

    dry = await label_finding_facts.label_graph(driver, apply=False)
    assert dry.facts == 1
    assert "derived_from" not in await edge_properties(driver, facts[ALICE[2]])

    labelled = await label_finding_facts.label_graph(driver, apply=True)

    assert labelled.facts == 1
    finding_only = await edge_properties(driver, facts[ALICE[2]])
    assert finding_only["status"] == "tentative"
    assert finding_only["source_kind"] == "assistant_derived"
    assert finding_only["derived_from"] == "finding"
    assert await edge_properties(driver, facts[BOB[2]]) == mixed_before
    session = ChatSession.new(scope.owner_user_id, dry_run=False)
    found = await graphiti_search.MemorySearchTool()._execute(
        scope.owner_user_id, session, query="Atlas"
    )
    await asyncio.gather(*hit_tasks)
    assert isinstance(found, MemorySearchResponse)
    assert _line(found.facts, ALICE[2]).startswith(_TAG)
    assert _TAG not in _line(found.facts, BOB[2])
    lines = await _warm_lines(scope)
    assert _line(lines, ALICE[2]).startswith(f"- {_TAG}")
    assert _TAG not in _line(lines, BOB[2])
    again = await label_finding_facts.label_graph(driver, apply=True)
    assert again.facts == 0, "a re-run labelled again"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_recall_does_not_ratify_a_finding_only_fact(
    scope_graph, stub_graphiti_client
) -> None:
    """Warm context's hit hook promotes the tentative fact a user's turn
    stated, as before, but not the labelled one."""
    driver, scope = scope_graph
    facts = await _seed(driver, scope, stub_graphiti_client)
    await label_finding_facts.label_graph(driver, apply=True)

    await _warm_lines(scope)
    lines = await _warm_lines(scope)

    assert _line(lines, ALICE[2]).startswith(f"- {_TAG}")
    assert await _status(driver, facts[ALICE[2]]) == "tentative"
    assert await _status(driver, facts[_PROPOSAL[2]]) == "active"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_sweep_never_retires_a_finding_only_fact(
    scope_graph, stub_graphiti_client
) -> None:
    """Past the grace period with no hits, the user's own tentative fact is
    superseded as unratified, as before; the labelled one is left alone."""
    driver, scope = scope_graph
    facts = await _seed(driver, scope, stub_graphiti_client)
    await label_finding_facts.label_graph(driver, apply=True)
    long_ago = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
    await driver.execute_query(
        "MATCH ()-[e:RELATES_TO]->() WHERE e.uuid IN $uuids "
        "SET e.created_at = $long_ago",
        uuids=[facts[ALICE[2]], facts[_PROPOSAL[2]]],
        long_ago=long_ago,
    )

    result = await run_ratification_pass(scope.owner_user_id)

    assert result.error is None
    assert (result.examined_count, result.superseded_count) == (1, 1)
    assert await _status(driver, facts[ALICE[2]]) == "tentative"
    assert await _status(driver, facts[_PROPOSAL[2]]) == "superseded"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_fact_labelled_after_the_sweep_listed_it_is_not_retired(
    scope_graph, stub_graphiti_client, mocker
) -> None:
    """The sweep lists a finding-only fact graphiti had already made
    tentative, the migration labels it, then the sweep's write runs: the
    write re-checks the label and leaves it. The order is forced through the
    hit-count read the sweep makes between its listing and its write."""
    driver, scope = scope_graph
    facts = await _seed(driver, scope, stub_graphiti_client)
    long_ago = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
    await driver.execute_query(
        "MATCH ()-[e:RELATES_TO {uuid: $uuid}]->() "
        "SET e.status = 'tentative', e.created_at = $long_ago",
        uuid=facts[ALICE[2]],
        long_ago=long_ago,
    )

    async def label_then_count(scope: MemoryScope, edge_uuid: str) -> int:
        await label_finding_facts.label_graph(driver, apply=True)
        return 0

    mocker.patch.object(ratification, "_get_hit_count", new=label_then_count)

    result = await run_ratification_pass(scope.owner_user_id)

    assert result.error is None
    assert result.superseded_count == 0
    labelled = await edge_properties(driver, facts[ALICE[2]])
    assert (labelled["status"], labelled["derived_from"]) == ("tentative", "finding")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_user_stating_a_finding_only_fact_ratifies_it(
    scope_graph, stub_graphiti_client
) -> None:
    driver, scope = scope_graph
    facts = await _seed(driver, scope, stub_graphiti_client)
    await label_finding_facts.label_graph(driver, apply=True)
    turn_states_alice = SimpleNamespace(
        episode=SimpleNamespace(uuid=facts["turn"]),
        edges=[
            SimpleNamespace(
                uuid=facts[ALICE[2]], episodes=[facts["finding"], facts["turn"]]
            )
        ],
    )

    await ingest._promote_restated(
        cast(Graphiti, SimpleNamespace(driver=driver)),
        cast(AddEpisodeResults, turn_states_alice),
    )

    promoted = await edge_properties(driver, facts[ALICE[2]])
    assert promoted["status"] == "active"
    assert promoted["ratified_at"] is not None
    assert _TAG not in _line(await _warm_lines(scope), ALICE[2])

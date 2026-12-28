"""A held call's ids named for the card: the table's coverage, each shape of
lookup, and the budget that keeps a slow one from holding the card."""

import asyncio
import re
import time
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.library.model import LibraryFolder
from backend.copilot.gate import references
from backend.copilot.gate.headline import _OBJECT_ID, gated_tools, headline_for
from backend.copilot.gate.references import (
    Fact,
    Reference,
    declared_entities,
    resolve_references,
    wanted_references,
)
from backend.copilot.gate.review import open_review, review_payload
from backend.copilot.model import ChatSession
from backend.executor.scheduler import GraphExecutionJobInfo
from backend.util.exceptions import NotFoundError

# The survey's definition of an id-shaped input: its name, or its description.
_ID_NAME = re.compile(r"(^|_)(ids?|uuids?)$|Ids?$")
_ID_WORD = re.compile(r"\b(id|ID|ids|IDs|uuid|UUID|identifier)\b")


def test_every_id_shaped_input_of_a_gated_tool_declares_its_entity():
    """A new tool's id must not fall back to a raw uuid unnoticed."""
    from backend.copilot.tools import get_tool

    missing = []
    for tool_name in sorted(gated_tools()):
        tool = get_tool(tool_name)
        assert tool is not None, tool_name
        for key, spec in (tool.parameters.get("properties") or {}).items():
            shaped = _ID_NAME.search(key) or _ID_WORD.search(
                spec.get("description") or ""
            )
            if shaped and "entity" not in spec:
                missing.append(f"{tool_name}.{key}")
    assert missing == [], 'give the parameter an "entity" (None if not ours)'


def test_every_declared_entity_has_a_resolver_and_every_resolver_a_gated_use():
    from backend.copilot.tools import TOOL_REGISTRY

    declared = {e for t in TOOL_REGISTRY for e in declared_entities(t).values() if e}
    assert declared <= set(references._RESOLVERS)
    gated = {e for t in gated_tools() for e in declared_entities(t).values() if e}
    assert gated == set(references._RESOLVERS)


def test_every_headline_id_is_one_its_schema_resolves():
    for tool, key in _OBJECT_ID.items():
        assert declared_entities(tool).get(key), f"{tool}.{key}"


async def test_a_single_id_resolves_to_its_name_and_page():
    lib = _library(folders={"f-111": "Q3 reports"})
    with patch.object(references, "library_db", return_value=lib):
        [ref] = await resolve_references(
            "delete_folder", {"folder_id": "f-111"}, "user-1", _session()
        )

    assert ref == Reference(
        key="folder_id",
        entity="library_folder",
        id="f-111",
        name="Q3 reports",
        href="/library?folder=f-111",
        kind="Library folder",
        meta=[Fact(text="0 workflows"), Fact(text="0 subfolders")],
        summary="0 workflows · 0 subfolders",
    )
    # Read where the folder lives.
    lib.get_folder.assert_awaited_once_with(
        "f-111", "user-1", organization_id="org-1", team_id_restriction="team-1"
    )


async def test_an_id_that_does_not_resolve_keeps_the_raw_id_and_no_link():
    """Not found and not owned look the same: the id, never a broken link."""
    lib = _library(folders={})
    with patch.object(references, "library_db", return_value=lib):
        [ref] = await resolve_references(
            "delete_folder", {"folder_id": "f-gone"}, "user-1", _session()
        )

    assert (ref.id, ref.name, ref.href) == ("f-gone", None, None)


async def test_a_list_resolves_each_element_up_to_the_cap():
    lib = _library(agents={f"a{i}": f"Agent {i}" for i in range(7) if i != 1})
    args = {"agent_ids": ["a0", "", *(f"a{i}" for i in range(1, 7))], "folder_id": None}
    with patch.object(references, "library_db", return_value=lib):
        refs = await resolve_references(
            "move_agents_to_folder", args, "user-1", _session()
        )

    assert [(r.id, r.name) for r in refs] == [
        ("a0", "Agent 0"),
        ("a1", None),
        ("a2", "Agent 2"),
        ("a3", "Agent 3"),
        ("a4", "Agent 4"),
    ]
    assert refs[0].href == "/library/agents/a0"
    assert lib.get_library_agent.await_count == references.MAX_LISTED


async def test_one_slow_lookup_is_cut_at_its_own_budget_and_the_rest_still_resolve():
    """A hung query must neither hold the card nor cost the other names."""
    lib = _library(folders={"f-dest": "Archive"})
    lib.get_folder = AsyncMock(side_effect=_folder_or_hang({"f-dest": "Archive"}))
    args = {"folder_id": "f-slow", "target_parent_id": "f-dest"}
    with (
        patch.object(references, "library_db", return_value=lib),
        patch.object(references, "LOOKUP_SECONDS", 0.05),
        patch.object(references, "CARD_SECONDS", 1.0),
    ):
        refs = await resolve_references("move_folder", args, "user-1", _session())

    assert [(r.key, r.name) for r in refs] == [
        ("folder_id", None),
        ("target_parent_id", "Archive"),
    ]


async def test_the_card_as_a_whole_is_cut_at_its_budget():
    lib = _library(folders={})
    lib.get_folder = AsyncMock(side_effect=_folder_or_hang({}))
    with (
        patch.object(references, "library_db", return_value=lib),
        patch.object(references, "LOOKUP_SECONDS", 30.0),
        patch.object(references, "CARD_SECONDS", 0.05),
    ):
        started = time.monotonic()
        [ref] = await resolve_references(
            "delete_folder", {"folder_id": "f-slow"}, "user-1", _session()
        )

    assert time.monotonic() - started < 5
    assert (ref.id, ref.name) == ("f-slow", None)


def test_an_external_id_is_never_looked_up():
    assert (
        wanted_references("create_feature_request", {"existing_issue_id": "L-1"}) == []
    )
    assert wanted_references("memory_forget_confirm", {"uuids": ["u1", "u2"]}) == []


def test_the_headline_takes_the_resolved_name_as_its_object():
    folder = Reference(
        key="folder_id", entity="library_folder", id="f-1", name="Q3 reports"
    )
    headline = headline_for("delete_folder", {"folder_id": "f-1"}, [folder])

    assert headline.text == "Delete a library folder “Q3 reports”"
    # The card does not list the folder a second time.
    assert headline.object_key == "folder_id"
    unresolved = folder.model_copy(update={"name": None})
    assert (
        headline_for("delete_folder", {}, [unresolved]).text
        == "Delete a library folder"
    )


def test_a_name_the_call_carries_wins_over_the_resolved_one():
    """``update_folder.name`` is the NEW name, which is what the user approves."""
    old = Reference(key="folder_id", entity="library_folder", id="f-1", name="Old")
    headline = headline_for("update_folder", {"folder_id": "f-1", "name": "New"}, [old])
    assert headline.text == "Update a library folder “New”"


def test_the_payload_freezes_the_references_and_the_named_headline():
    ref = Reference(
        key="schedule_id",
        entity="schedule",
        id="sch-1",
        name="Daily digest",
        href="/library/followups",
    )
    payload = review_payload(
        "pause_schedule", {"schedule_id": "sch-1"}, references=[ref]
    )

    assert payload["references"] == [ref.model_dump()]
    assert payload["headline"] == {
        "ask": "Pause a schedule",
        "object": "Daily digest",
        "object_key": "schedule_id",
    }


async def test_holding_a_call_resolves_its_ids_into_the_stored_card():
    lib = _library(folders={"f-111": "Q3 reports"})
    reviews = MagicMock(get_or_create_human_review=AsyncMock())
    session = ChatSession.new(user_id="user-1", dry_run=False)
    with (
        patch.object(references, "library_db", return_value=lib),
        patch("backend.copilot.gate.review.review_db", return_value=reviews),
    ):
        headline = await open_review(
            "rid", "user-1", session, "delete_folder", {"folder_id": "f-111"}, ""
        )

    assert (
        headline is not None and headline.text == "Delete a library folder “Q3 reports”"
    )
    stored = reviews.get_or_create_human_review.await_args.kwargs
    assert stored["message"] == "Delete a library folder “Q3 reports”"
    assert stored["input_data"]["references"][0]["name"] == "Q3 reports"


@pytest.mark.parametrize(
    "owner, session_id, expected",
    [
        ("user-1", "s-mine", "Ada"),
        ("user-2", "s-mine", None),
        ("user-1", "s-other", None),
    ],
)
async def test_a_pending_team_change_is_named_only_in_its_own_chat(
    owner, session_id, expected
):
    from backend.copilot.tools.expert_proposal import ExpertChangeProposal
    from backend.copilot.tools.models import ExpertChangePreview

    proposal = ExpertChangeProposal(
        user_id=owner,
        session_id=session_id,
        preview=ExpertChangePreview(kind="hire", name="Ada"),
    )
    redis = MagicMock(get=AsyncMock(return_value=proposal.model_dump_json()))
    session = ChatSession.new(user_id="user-1", dry_run=False)
    session.session_id = "s-mine"
    with patch.object(references, "get_redis_async", AsyncMock(return_value=redis)):
        [ref] = await resolve_references(
            "confirm_expert_change", {"confirmation_id": "c-1"}, "user-1", session
        )

    assert ref.name == expected
    # Read only: a proposal it will not name is left for the tool to refuse.
    redis.delete.assert_not_called()


@pytest.mark.parametrize(
    "change, hand_off, name, kind",
    [
        (
            "hire",
            True,
            "Ada to take on the Printify order pipeline",
            "New hire with a first task",
        ),
        ("hire", False, "Ada", "New hire"),
        # SECRT-3401: a created expert takes its task the same way.
        (
            "raise",
            True,
            "Ada to take on the Printify order pipeline",
            "New expert with a first task",
        ),
    ],
)
async def test_a_held_hire_names_the_task_its_confirm_would_start(
    change, hand_off, name, kind
):
    """Confirming a hire's hand-off id also starts the task, so a held confirm
    must say so; the hire-only id of the same hire reads as the plain hire
    (#16101 review)."""
    from backend.copilot.tools.expert_proposal import ExpertChangeProposal
    from backend.copilot.tools.models import ExpertChangePreview, ExpertHandoffTask

    session = _session()
    proposal = ExpertChangeProposal(
        user_id="user-1",
        session_id=session.session_id,
        preview=ExpertChangePreview(kind=change, name="Ada"),
        handoff=ExpertHandoffTask(
            title="the Printify order pipeline", brief="Move Etsy orders."
        ),
        hand_off=hand_off,
        sibling_confirmation_id="c-2",
    )
    redis = MagicMock(get=AsyncMock(return_value=proposal.model_dump_json()))
    with patch.object(references, "get_redis_async", AsyncMock(return_value=redis)):
        [ref] = await resolve_references(
            "confirm_expert_change", {"confirmation_id": "c-1"}, "user-1", session
        )

    assert ref.name == name
    assert ref.kind == kind


async def test_a_held_hire_is_named_however_slow_the_whole_roster_is():
    """Prod timed out listing every template inside the budget and showed the
    raw id instead of the name (2026-09-30); the template is read by id now."""
    from backend.copilot.tools.expert_proposal import ExpertChangeProposal
    from backend.copilot.tools.models import ExpertChangePreview

    session = _session()
    proposal = ExpertChangeProposal(
        user_id="user-1",
        session_id=session.session_id,
        preview=ExpertChangePreview(kind="hire", name="Ada", template_id="tpl-ada"),
    )
    redis = MagicMock(get=AsyncMock(return_value=proposal.model_dump_json()))
    template = MagicMock(id="tpl-ada", categories=["Finance"])
    template.bundled_skills = [MagicMock(title="Payroll")]

    async def list_the_roster():
        await asyncio.sleep(references.LOOKUP_SECONDS * 10)
        return [template]

    experts = MagicMock()
    experts.list_templates = AsyncMock(side_effect=list_the_roster)
    experts.get_template = AsyncMock(return_value=template)
    experts.with_bundled_skills = AsyncMock(side_effect=lambda ts, _: ts)
    with (
        patch.object(references, "get_redis_async", AsyncMock(return_value=redis)),
        patch.object(references, "experts_db", return_value=experts),
    ):
        [ref] = await resolve_references(
            "confirm_expert_change", {"confirmation_id": "c-1"}, "user-1", session
        )

    assert ref.name == "Ada"
    assert ref.skills == ["Payroll"]


def _session() -> ChatSession:
    return ChatSession.new(user_id="user-1", dry_run=False)


def _library(
    folders: dict[str, str] | None = None, agents: dict[str, str] | None = None
):
    folders, agents = folders or {}, agents or {}

    async def get_folder(folder_id: str, user_id: str, **_scope):
        if folder_id not in folders:
            raise NotFoundError(f"Folder #{folder_id} not found")
        return _folder(folder_id, user_id, folders[folder_id])

    async def get_library_agent(agent_id: str, user_id: str):
        if agent_id not in agents:
            raise NotFoundError(f"Library agent #{agent_id} not found")
        agent = MagicMock(id=agent_id)
        agent.name = agents[agent_id]
        agent.description = ""
        agent.graph_version, agent.folder_name, agent.last_run_at = 1, None, None
        return agent

    lib = MagicMock()
    # Every id is a folder of the user's, in one workspace, which `get_folder`
    # then reads.
    lib.get_folder_scope = AsyncMock(return_value=("org-1", "team-1"))
    lib.get_folder = AsyncMock(side_effect=get_folder)
    lib.get_library_agent = AsyncMock(side_effect=get_library_agent)
    return lib


def _folder_or_hang(folders: dict[str, str]):
    async def get_folder(folder_id: str, user_id: str, **_scope):
        if folder_id not in folders:
            await asyncio.Event().wait()
        return _folder(folder_id, user_id, folders[folder_id])

    return get_folder


def _folder(folder_id: str, user_id: str, name: str) -> LibraryFolder:
    now = datetime.now(UTC)
    return LibraryFolder(
        id=folder_id, user_id=user_id, name=name, created_at=now, updated_at=now
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("  Sends the\n morning   digest ", "Sends the morning digest"),
        ("x" * 200, "x" * 139 + "…"),
        ("   ", None),
        (None, None),
    ],
)
def test_a_summary_is_one_short_line_or_none(text, expected):
    assert references._one_line(text) == expected


async def test_a_resolved_agent_carries_its_card_for_the_hover():
    ref = await _resolved_agent(description="Sends the morning digest")

    assert (ref.kind, ref.name, ref.description) == (
        "Workflow",
        "Digest",
        "Sends the morning digest",
    )
    assert [fact.text for fact in ref.meta] == ["Version 1", "Never run"]
    assert ref.summary == "Version 1 · Never run"


async def test_a_long_description_is_capped_for_the_card():
    ref = await _resolved_agent(description="word " * 100)

    assert ref.description is not None
    assert len(ref.description) == 240 and ref.description.endswith("…")


async def test_without_facts_the_summary_is_the_description():
    lib = MagicMock()
    lib.get_preset = AsyncMock(
        return_value=MagicMock(
            description="Posts at noon", webhook_id=None, is_active=True, graph_id="g"
        )
    )
    lib.get_preset.return_value.name = "Noon post"
    lib.get_library_agent_by_graph_id = AsyncMock(return_value=None)
    with patch.object(references, "library_db", return_value=lib):
        [ref] = await resolve_references(
            "delete_preset", {"preset_id": "p-1"}, "user-1", _session()
        )

    assert (ref.kind, ref.meta, ref.summary) == ("Template", [], "Posts at noon")


async def _resolved_agent(description: str) -> Reference:
    lib = _library(agents={"a0": "Digest"})
    agent = await lib.get_library_agent("a0", "user-1")
    agent.description = description
    lib.get_library_agent = AsyncMock(return_value=agent)
    with patch.object(references, "library_db", return_value=lib):
        [ref] = await resolve_references(
            "move_agents_to_folder", {"agent_ids": ["a0"]}, "user-1", _session()
        )
    return ref


@pytest.mark.parametrize(
    "next_run, expected",
    [
        (
            "2026-09-25T07:00:00+00:00",
            "Runs every day at 7:00 AM · Next run 2026-09-25",
        ),
        ("", "Runs every day at 7:00 AM · Paused"),
    ],
)
async def test_a_schedule_summary_says_when_it_runs_next_or_that_it_is_paused(
    next_run, expected
):
    job = GraphExecutionJobInfo(
        id="sch-1",
        name="Daily digest",
        next_run_time=next_run,
        user_id="user-1",
        graph_id="g-1",
        graph_version=1,
        cron="0 7 * * *",
        input_data={},
    )
    scheduler = MagicMock(get_execution_schedules=AsyncMock(return_value=[job]))
    lib = MagicMock(get_library_agent_by_graph_id=AsyncMock(return_value=None))
    with (
        patch.object(references, "get_scheduler_client", return_value=scheduler),
        patch.object(references, "library_db", return_value=lib),
    ):
        [ref] = await resolve_references(
            "pause_schedule", {"schedule_id": "sch-1"}, "user-1", _session()
        )

    assert (ref.name, ref.summary) == ("Daily digest", expected)
    # The card words the cadence and the next run itself, from the raw values.
    assert ref.meta[0].cron == "0 7 * * *"
    if next_run:
        assert ref.meta[1].at == datetime.fromisoformat(next_run)


async def test_a_schedule_its_words_cannot_name_never_shows_its_cron():
    job = GraphExecutionJobInfo(
        id="sch-1",
        name="Inbox sweep",
        next_run_time="",
        user_id="user-1",
        graph_id="g-1",
        graph_version=1,
        cron="*/15 9-17 * * 1-5",
        input_data={},
    )
    scheduler = MagicMock(get_execution_schedules=AsyncMock(return_value=[job]))
    lib = MagicMock(get_library_agent_by_graph_id=AsyncMock(return_value=None))
    with (
        patch.object(references, "get_scheduler_client", return_value=scheduler),
        patch.object(references, "library_db", return_value=lib),
    ):
        [ref] = await resolve_references(
            "pause_schedule", {"schedule_id": "sch-1"}, "user-1", _session()
        )

    assert ref.summary == "Runs on a schedule · Paused"
    # The card may still word it from the raw value.
    assert ref.meta[0].cron == "*/15 9-17 * * 1-5"

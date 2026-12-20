import json
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.experts.models import (
    Expert,
    ExpertActivity,
    ExpertActivityDay,
    ExpertRun,
)
from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.api.features.memory.models import MemoryFact
from backend.copilot.tools.design_page import PageResponse
from backend.data.execution import ExecutionStatus, GraphExecution, GraphExecutionMeta

from . import service
from .db import PageRecord
from .design import ExpertStatusSection, PageDesign
from .design_test import DRAFT, DRAFT_FORM, IDEAS, agent
from .resolve import _EXPERT_KINDS, COULD_NOT_LOAD, GONE, resolve_page
from .resolved import ResolvedPage
from .sources import PageSources

# The organization every collection and page here is made in.
ORG = "org-pages-test"

_MODULE = "backend.api.features.pages.resolve"
NOW = datetime(2026, 11, 21, 12, tzinfo=UTC)
EXPERT = Expert.model_construct(
    id="nadia", name="Nadia", is_archived=False, is_template=False
)


def meta(
    run_id: str,
    graph_id: str = "graph-ideas",
    *,
    status: ExecutionStatus = ExecutionStatus.COMPLETED,
    inputs: dict[str, Any] | None = None,
    cost: int = 0,
    summary: str | None = None,
    minutes_ago: int = 0,
) -> GraphExecutionMeta:
    started = NOW - timedelta(minutes=minutes_ago)
    return GraphExecutionMeta.model_construct(
        id=run_id,
        graph_id=graph_id,
        status=status,
        inputs=inputs or {},
        is_dry_run=False,
        started_at=started,
        ended_at=started + timedelta(seconds=30),
        stats=GraphExecutionMeta.Stats.model_construct(
            cost=cost, duration=30.0, activity_status=summary
        ),
    )


def run(
    run_id: str,
    outputs: dict[str, list[Any]],
    graph_id: str = "graph-ideas",
    *,
    status: ExecutionStatus = ExecutionStatus.COMPLETED,
    minutes_ago: int = 0,
) -> GraphExecution:
    started = meta(run_id, graph_id, status=status, minutes_ago=minutes_ago)
    return GraphExecution.model_construct(**dict(started), outputs=outputs)


KEYWORDS = [{"keyword": "remote work"}, {"keyword": "four-day week"}]


class Fakes:
    """The data each section reads, keyed the way the readers ask for it."""

    def __init__(self) -> None:
        self.recent: dict[str, list[GraphExecutionMeta]] = {}
        self.latest: dict[str, GraphExecution] = {}
        self.full: dict[str, GraphExecution] = {}
        self.reviews: list[PendingHumanReviewModel] = []
        self.paused_by_expert: list[GraphExecutionMeta] = []
        self.presets: list[Any] = []
        self.facts: list[MemoryFact] = []
        self.expert_runs: list[ExpertRun] = []
        self.activity = ExpertActivity(timezone="UTC", days=[])
        self.expert_spend = 120

    async def get_graph_executions(self, **kw: Any) -> list[GraphExecutionMeta]:
        if kw.get("execution_ids"):
            return [self.full[i] for i in kw["execution_ids"] if i in self.full]
        if kw.get("expert_id"):
            statuses = kw.get("statuses") or []
            return self.paused_by_expert if ExecutionStatus.REVIEW in statuses else []
        runs = self.recent.get(kw["graph_id"], [])
        if kw.get("statuses") == [ExecutionStatus.COMPLETED]:
            done = self.latest.get(kw["graph_id"])
            return [done] if done else []
        return runs

    async def pending_reviews(
        self,
        user_id: str,
        page: int,
        page_size: int,
        graph_id: str | None = None,
        graph_exec_ids: list[str] | None = None,
        chat_expert_id: str | None = None,
    ) -> list[PendingHumanReviewModel]:
        # Scoped before the page is cut, as the query is.
        def in_scope(r: PendingHumanReviewModel) -> bool:
            if graph_exec_ids is None and chat_expert_id is None:
                return True
            from_run = graph_exec_ids is not None and r.graph_exec_id in graph_exec_ids
            from_chat = bool(r.session_id) and r.expert_id == chat_expert_id
            return from_run or from_chat

        scoped = [
            r for r in self.reviews if graph_id in (None, r.graph_id) and in_scope(r)
        ]
        return scoped[:page_size]

    async def get_graph_execution(
        self, user_id: str, execution_id: str
    ) -> GraphExecution | None:
        return self.full.get(execution_id) or next(
            (r for r in self.latest.values() if r.id == execution_id), None
        )


@pytest.fixture
def fakes() -> Any:
    data = Fakes()
    execution = MagicMock(
        get_graph_executions=AsyncMock(side_effect=data.get_graph_executions),
        get_graph_execution=AsyncMock(side_effect=data.get_graph_execution),
    )
    library = MagicMock(
        list_presets=AsyncMock(
            side_effect=lambda *a, **k: MagicMock(presets=data.presets)
        )
    )
    reviews = MagicMock(
        get_pending_reviews_for_user=AsyncMock(side_effect=data.pending_reviews)
    )
    experts = MagicMock(
        list_expert_runs=AsyncMock(side_effect=lambda *a: data.expert_runs),
        get_expert_activity=AsyncMock(side_effect=lambda *a: data.activity),
    )
    costs = MagicMock(
        get_expert_spend_cents=AsyncMock(side_effect=lambda *a: data.expert_spend)
    )
    with (
        patch(f"{_MODULE}.execution_db", return_value=execution),
        patch(f"{_MODULE}.execution_cost_db", return_value=costs),
        patch(f"{_MODULE}.library_db", return_value=library),
        patch(f"{_MODULE}.review_db", return_value=reviews),
        patch(f"{_MODULE}.experts_db", return_value=experts),
        patch(
            f"{_MODULE}.read_live_facts", AsyncMock(side_effect=lambda *a: data.facts)
        ),
    ):
        yield data


SOURCES = PageSources(
    workflows={"ideas": IDEAS, "draft": DRAFT},
    experts={"nadia": EXPERT},
    organization_id=ORG,
)


async def resolve(*sections: dict[str, Any], **kw: Any) -> ResolvedPage:
    design = PageDesign.model_validate({"title": "Posts", "sections": list(sections)})
    return await resolve_page("user-1", design, kw.pop("sources", SOURCES), **kw)


ROW_TABLE = {
    "kind": "latest_result",
    "workflow": "ideas",
    "cards": [
        {
            "type": "table",
            "output": "keywords",
            "columns": [{"label": "Keyword", "key": "keyword"}],
            "row_action": {
                "label": "Draft",
                "workflow": "draft",
                "input": "keyword",
                "column": "keyword",
            },
        }
    ],
}
BOUND_FORM = {
    "kind": "run_form",
    "workflow": "draft",
    "fields": [
        {"input": "keyword", "from_output": {"workflow": "ideas", "output": "topic"}}
    ],
}


@pytest.mark.asyncio
async def test_a_row_button_carries_each_rows_value_and_a_bound_field_starts_from_the_output(
    fakes: Fakes,
) -> None:
    fakes.latest["graph-ideas"] = run(
        "ideas-1", {"keywords": [KEYWORDS], "topic": ["work"]}
    )

    table, form = (await resolve(ROW_TABLE, BOUND_FORM)).sections

    assert table.kind == "latest_result" and form.kind == "run_form"
    (row_run,) = table.row_runs
    assert (row_run.library_agent_id, row_run.input, row_run.values) == (
        "draft",
        "keyword",
        ["remote work", "four-day week"],
    )
    assert form.fields[0].default == "work"


TYPED_SOURCE = agent(
    "source",
    outputs={
        "rows": {"type": "array"},
        "urgent": {},
        "tags": {},
        "note": {},
        "none": {},
    },
)
TYPED_TARGET = agent(
    "target",
    {
        "id": {"type": "integer"},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "urgent": {"type": "boolean"},
        "tags": {"type": "array"},
        "title": {"type": "string"},
    },
)
LONG_NOTE = "x" * 600


def row_table(column: str) -> dict[str, Any]:
    return {
        "type": "table",
        "output": "rows",
        "columns": [{"label": "Id", "key": "id"}, {"label": "Note", "key": "note"}],
        "row_action": {
            "label": "Open",
            "workflow": "target",
            "input": column,
            "column": column,
        },
    }


@pytest.mark.asyncio
async def test_a_row_button_and_a_bound_field_pass_values_as_their_input_takes_them(
    fakes: Fakes,
) -> None:
    """Display text (1,234, a clipped note, "false", a blank's "—") never reaches a run."""
    fakes.latest["graph-source"] = run(
        "s1",
        {
            "rows": [[{"id": 1234, "note": LONG_NOTE}, {"id": 5678, "note": ""}]],
            "urgent": [False],
            "tags": [["a", "b"]],
            "note": [{"k": 1}],
            "none": [None],
        },
        "graph-source",
    )
    bound = [
        {"input": name, "from_output": {"workflow": "source", "output": name}}
        for name in ("urgent", "tags", "note")
    ]
    # An output with no value leaves the field on its default, not "null".
    bound.append(
        {
            "input": "title",
            "default": "fallback",
            "from_output": {"workflow": "source", "output": "none"},
        }
    )

    result, form = (
        await resolve(
            {
                "kind": "latest_result",
                "workflow": "source",
                "cards": [row_table("id"), row_table("note")],
            },
            {"kind": "run_form", "workflow": "target", "fields": bound},
            sources=PageSources(
                workflows={"source": TYPED_SOURCE, "target": TYPED_TARGET},
                organization_id=ORG,
            ),
        )
    ).sections

    assert result.kind == "latest_result" and form.kind == "run_form"
    assert [r.values for r in result.row_runs] == [[1234, 5678], [LONG_NOTE, ""]]
    assert result.blocks[1].rows[1] == ["5,678", "—"]
    assert [(f.input, f.default) for f in form.fields[:4]] == [
        ("urgent", False),
        ("tags", ["a", "b"]),
        ("note", '{"k": 1}'),
        ("title", "fallback"),
    ]


@pytest.mark.asyncio
async def test_a_followed_run_replaces_the_latest_for_its_workflow_only(
    fakes: Fakes,
) -> None:
    fakes.latest["graph-ideas"] = run("old", {"keywords": [KEYWORDS], "topic": ["old"]})
    followed = run("new", {"keywords": [KEYWORDS[:1]], "topic": ["new"]})

    table, form = (await resolve(ROW_TABLE, BOUND_FORM, followed=[followed])).sections

    assert table.run_id == "new" and table.row_runs[0].values == ["remote work"]
    assert form.fields[0].default == "new"


@pytest.mark.parametrize(
    "case, status, minutes_ago, shown",
    [
        ("finished, then a scheduled run finished", ExecutionStatus.COMPLETED, 10, "s"),
        ("still running", ExecutionStatus.RUNNING, 10, "mine"),
        ("failed after the last finished run", ExecutionStatus.FAILED, 1, "mine"),
    ],
)
@pytest.mark.asyncio
async def test_a_followed_run_shows_until_a_later_run_finishes(
    fakes: Fakes, case: str, status: ExecutionStatus, minutes_ago: int, shown: str
) -> None:
    fakes.latest["graph-ideas"] = run(
        "s", {"keywords": [KEYWORDS], "topic": ["s"]}, minutes_ago=5
    )
    mine = run(
        "mine",
        {"keywords": [KEYWORDS], "topic": ["mine"]},
        status=status,
        minutes_ago=minutes_ago,
    )

    table, form = (await resolve(ROW_TABLE, BOUND_FORM, followed=[mine])).sections

    assert (table.run_id, form.fields[0].default) == (shown, shown), case


@pytest.mark.asyncio
async def test_a_form_starts_from_the_last_runs_inputs_and_keeps_optional_inputs(
    fakes: Fakes,
) -> None:
    wide = agent(
        "wide", {"a": {"type": "string"}, "b": {"type": "string", "default": "x"}}
    )
    fakes.recent["graph-wide"] = [meta("r1", "graph-wide", inputs={"a": "last"})]

    (form,) = (
        await resolve(
            {"kind": "run_form", "workflow": "wide", "fields": [{"input": "a"}]},
            sources=PageSources(workflows={"wide": wide}, organization_id=ORG),
        )
    ).sections

    assert [(f.input, f.default, f.group) for f in form.fields] == [
        ("a", "last", None),
        ("b", "x", "More options"),
    ]


@pytest.mark.asyncio
async def test_run_history_numbers_and_trend_read_the_recent_runs(fakes: Fakes) -> None:
    runs = [meta(f"d{i}", "graph-draft", cost=10 * i, minutes_ago=i) for i in range(3)]
    fakes.recent["graph-draft"] = runs
    fakes.full = {
        r.id: run(r.id, {"title": [f"Post {r.id}"]}, "graph-draft") for r in runs
    }

    history, numbers, trend = (
        await resolve(
            {
                "kind": "run_history",
                "workflow": "draft",
                "columns": [{"label": "Title", "output": "title"}],
            },
            {"kind": "run_numbers", "workflow": "draft", "period": "7d"},
            {"kind": "run_trend", "workflow": "draft", "value": "cost", "runs": 5},
        )
    ).sections

    assert [row.cells for row in history.rows] == [
        ["Post d0"],
        ["Post d1"],
        ["Post d2"],
    ]
    assert [(i.label, i.value) for i in numbers.block.items] == [
        ("Runs", "3"),
        ("Succeeded", "100%"),
        ("Spent", "$0.30"),
    ]
    assert trend.block is not None and trend.block.series[0].values == [0.2, 0.1, 0.0]


@pytest.mark.asyncio
async def test_numbers_at_the_run_cap_read_as_at_least(fakes: Fakes) -> None:
    fakes.recent["graph-draft"] = [
        meta(f"d{i}", "graph-draft", cost=10) for i in range(3)
    ]

    with patch(f"{_MODULE}._MAX_COUNTED_RUNS", 3):
        (numbers,) = (
            await resolve({"kind": "run_numbers", "workflow": "draft", "period": "30d"})
        ).sections

    assert [(i.label, i.value) for i in numbers.block.items] == [
        ("Runs", "3+"),
        ("Succeeded", "100%"),
        ("Spent", "$0.30+"),
    ]


@pytest.mark.asyncio
async def test_quick_runs_list_only_active_templates_without_a_trigger(
    fakes: Fakes,
) -> None:
    def preset(name: str, active: bool = True, webhook: str | None = None) -> Any:
        return MagicMock(
            id=name, is_active=active, webhook_id=webhook, **{"name": name}
        )

    fakes.presets = [
        preset("a"),
        preset("off", active=False),
        preset("hook", webhook="w"),
        *map(preset, "bcde"),
    ]
    for p in fakes.presets:
        p.name = p.id

    (quick,) = (await resolve({"kind": "quick_runs", "workflow": "ideas"})).sections

    assert [t.name for t in quick.templates] == ["a", "b", "c", "d"]


def review(
    exec_id: str | None,
    graph_id: str | None,
    *,
    chat: str | None = None,
    expert_id: str | None = None,
) -> PendingHumanReviewModel:
    return PendingHumanReviewModel.model_construct(
        node_exec_id=f"n-{exec_id or chat}",
        graph_exec_id=exec_id,
        graph_id=graph_id,
        session_id=chat,
        expert_id=expert_id,
        payload={"amount": 2400},
    )


@pytest.mark.asyncio
async def test_waiting_is_scoped_to_its_workflow_its_expert_or_nothing(
    fakes: Fakes,
) -> None:
    fakes.reviews = [
        review("x1", "graph-ideas"),
        review("x2", "graph-other"),
        review("x3", "graph-z", expert_id="nadia"),
        # Spend approvals asked in a chat: no run behind them.
        review(None, None, chat="her-chat", expert_id="nadia"),
        review(None, None, chat="his-chat", expert_id="omar"),
    ]
    fakes.paused_by_expert = [meta("x3", "graph-z", status=ExecutionStatus.REVIEW)]

    by_workflow, by_expert, everything = (
        await resolve(
            {"kind": "waiting", "workflow": "ideas"},
            {"kind": "waiting", "expert": "nadia"},
            {"kind": "waiting"},
        )
    ).sections

    assert [r.node_exec_id for r in by_workflow.reviews] == ["n-x1"]
    assert [r.node_exec_id for r in by_expert.reviews] == ["n-x3", "n-her-chat"]
    assert len(everything.reviews) == 5
    assert (by_workflow.scope_name, by_expert.scope_name, everything.scope_name) == (
        "Ideas",
        "Nadia",
        None,
    )


@pytest.mark.asyncio
async def test_a_scoped_waiting_section_finds_its_approval_behind_50_newer_ones(
    fakes: Fakes,
) -> None:
    newer = [review(f"o{i}", "graph-other") for i in range(50)]
    fakes.reviews = [*newer, review("x1", "graph-ideas"), review("x2", "graph-z")]
    fakes.paused_by_expert = [meta("x2", "graph-z", status=ExecutionStatus.REVIEW)]

    by_workflow, by_expert = (
        await resolve(
            {"kind": "waiting", "workflow": "ideas"},
            {"kind": "waiting", "expert": "nadia"},
        )
    ).sections

    assert [r.graph_exec_id for r in by_workflow.reviews] == ["x1"]
    assert [r.graph_exec_id for r in by_expert.reviews] == ["x2"]


@pytest.mark.asyncio
async def test_expert_sections_read_its_work_memory_and_activity(fakes: Fakes) -> None:
    fakes.expert_runs = [
        ExpertRun.model_construct(
            execution_id="w1",
            agent_name="Competitor watch",
            status="completed",
            started_at=NOW,
            link="/x",
        )
    ]
    fakes.full["w1"] = meta("w1", summary="Found two pricing changes.")
    fakes.facts = [
        MemoryFact(uuid="f", fact="Acme cut prices.", name="n", source="a", target="b")
    ]
    fakes.activity = ExpertActivity(
        timezone="UTC",
        days=[
            ExpertActivityDay(day=date(2026, 11, d), sessions=1, runs=d)
            for d in (20, 21)
        ],
    )
    composed = MagicMock(status="ready", detail="Ready", spend_cents=120)

    with patch(f"{_MODULE}.compose_agent_statuses", return_value=[composed]) as compose:
        status, work, learned, activity = (
            await resolve(
                {"kind": "expert_status", "expert": "nadia"},
                {"kind": "expert_work", "expert": "nadia"},
                {"kind": "expert_learned", "expert": "nadia"},
                {"kind": "expert_activity", "expert": "nadia"},
            )
        ).sections

    assert compose.call_args.kwargs["spend_by_expert"] == {"nadia": 120}
    assert (status.status, status.spend_cents) == ("ready", 120)
    assert work.items[0].summary == "Found two pricing changes."
    assert [f.fact for f in learned.facts] == ["Acme cut prices."]
    assert activity.block is not None and activity.block.series[1].values == [
        20.0,
        21.0,
    ]


def going(run_id: str, status: ExecutionStatus) -> GraphExecution:
    return GraphExecution.model_construct(
        **dict(meta(run_id, status=status)), outputs={}
    )


@pytest.mark.parametrize(
    "case, sections, followed, work, expert_status, expected",
    [
        ("followed run, form only", [BOUND_FORM], ["RUNNING"], [], "ready", True),
        ("followed run finished", [BOUND_FORM], ["COMPLETED"], [], "ready", False),
        ("followed run waits on a person", [ROW_TABLE], ["REVIEW"], [], "ready", False),
        (
            "expert working",
            [{"kind": "expert_status", "expert": "nadia"}],
            [],
            [],
            "working",
            True,
        ),
        (
            "expert work queued",
            [{"kind": "expert_work", "expert": "nadia"}],
            [],
            ["queued"],
            "ready",
            True,
        ),
        (
            "expert work done",
            [{"kind": "expert_work", "expert": "nadia"}],
            [],
            ["completed"],
            "ready",
            False,
        ),
    ],
)
@pytest.mark.asyncio
async def test_the_page_reads_as_running_only_while_a_run_it_shows_or_follows_is_going(
    fakes: Fakes,
    case: str,
    sections: list[dict[str, Any]],
    followed: list[str],
    work: list[str],
    expert_status: str,
    expected: bool,
) -> None:
    fakes.expert_runs = [
        ExpertRun.model_construct(
            execution_id=f"w{i}",
            agent_name="Watch",
            status=status,
            started_at=NOW,
            link="/x",
        )
        for i, status in enumerate(work)
    ]
    composed = MagicMock(status=expert_status, detail="", spend_cents=0)
    runs = [going(f"f{i}", ExecutionStatus(s)) for i, s in enumerate(followed)]

    with patch(f"{_MODULE}.compose_agent_statuses", return_value=[composed]):
        page = await resolve(*sections, followed=runs)

    assert page.running is expected, case


@pytest.mark.asyncio
async def test_one_section_that_fails_reads_couldnt_load_and_the_rest_still_show(
    fakes: Fakes,
) -> None:
    fakes.latest["graph-ideas"] = run(
        "ideas-1", {"keywords": [KEYWORDS], "topic": ["work"]}
    )
    boom = AsyncMock(side_effect=RuntimeError("boom"))
    with patch.dict(_EXPERT_KINDS, {ExpertStatusSection: boom}):
        text, broken, table, form = (
            await resolve(
                {"kind": "text", "body": "Hello"},
                {"kind": "expert_status", "expert": "nadia"},
                ROW_TABLE,
                BOUND_FORM,
            )
        ).sections

    assert (text.kind, table.kind, form.kind) == ("text", "latest_result", "run_form")
    assert (broken.kind, broken.reason, broken.message) == (
        "notice",
        "failed",
        COULD_NOT_LOAD,
    )


@pytest.mark.asyncio
async def test_a_gone_source_and_one_that_failed_to_load_read_differently(
    fakes: Fakes,
) -> None:
    sources = PageSources(
        workflows={"ideas": None, "draft": None}, failed={"draft"}, organization_id=ORG
    )

    gone, failed = (
        await resolve(
            {"kind": "schedule", "workflow": "ideas"},
            {"kind": "schedule", "workflow": "draft"},
            sources=sources,
        )
    ).sections

    assert (gone.reason, gone.message) == ("stale", GONE.format(source="workflow"))
    assert (failed.reason, failed.message) == ("failed", COULD_NOT_LOAD)


FIXTURE = (
    Path(__file__).parents[5]
    / "frontend/src/app/(platform)/copilot/components/DesignPage/__tests__"
    / "pageOutput.json"
)


@pytest.mark.asyncio
async def test_the_tool_output_matches_the_frontend_fixture(fakes: Fakes) -> None:
    """The chat card's test renders this same file, so the two can't drift."""
    fakes.latest["graph-ideas"] = run(
        "ideas-1", {"keywords": [KEYWORDS], "topic": ["work"]}
    )
    page = await resolve(
        {"kind": "text", "body": "Pick a keyword to draft."}, ROW_TABLE, BOUND_FORM
    )
    response = PageResponse(message="Preview shown to the user.", page=page)
    output = json.loads(response.model_dump_json(exclude_none=True))

    if os.environ.get("UPDATE_PAGE_FIXTURE"):
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(output, indent=2) + "\n")

    assert output == json.loads(FIXTURE.read_text())


@pytest.mark.asyncio
async def test_the_latest_result_reaches_past_a_streak_of_dry_runs() -> None:
    real = run("real", {"topic": ["work"]})
    dry = [meta(f"dry-{i}").model_copy(update={"is_dry_run": True}) for i in range(12)]
    completed = [*dry, real]

    async def page_of(**kw: Any) -> list[GraphExecutionMeta]:
        start = kw.get("offset") or 0
        return completed[start : start + kw["limit"]]

    execution = MagicMock(
        get_graph_executions=AsyncMock(side_effect=page_of),
        get_graph_execution=AsyncMock(return_value=real),
    )
    with patch(f"{_MODULE}.execution_db", return_value=execution):
        (latest,) = (
            await resolve({"kind": "latest_result", "workflow": "ideas", "cards": []})
        ).sections

    assert latest.kind == "latest_result" and latest.run_id == "real"
    assert execution.get_graph_execution.await_args.kwargs["execution_id"] == "real"


@pytest.mark.asyncio
async def test_recent_runs_page_past_a_streak_of_dry_runs(fakes: Fakes) -> None:
    dry = [
        meta(f"dry-{i}", "graph-draft", inputs={"keyword": "dry"}).model_copy(
            update={"is_dry_run": True}
        )
        for i in range(30)
    ]
    recent = [*dry, meta("real", "graph-draft", inputs={"keyword": "real"})]

    async def page_of(**kw: Any) -> list[GraphExecutionMeta]:
        start = kw.get("offset") or 0
        return recent[start : start + kw["limit"]]

    execution = MagicMock(
        get_graph_executions=AsyncMock(side_effect=page_of),
        get_graph_execution=AsyncMock(
            return_value=run("real", {"title": ["Post"]}, "graph-draft")
        ),
    )
    history_section = {
        "kind": "run_history",
        "workflow": "draft",
        "columns": [{"label": "Title", "output": "title"}],
    }
    with patch(f"{_MODULE}.execution_db", return_value=execution):
        form, history = (await resolve(DRAFT_FORM, history_section)).sections

    assert form.fields[0].default == "real"
    assert [(row.run_id, row.cells) for row in history.rows] == [("real", ["Post"])]


@pytest.mark.asyncio
async def test_a_trend_skips_a_run_whose_output_is_not_a_finite_number(
    fakes: Fakes,
) -> None:
    outputs = {"d0": "NaN", "d1": 2, "d2": 1}
    fakes.recent["graph-draft"] = [
        meta(run_id, "graph-draft", minutes_ago=i) for i, run_id in enumerate(outputs)
    ]
    fakes.full = {
        run_id: run(run_id, {"title": [value]}, "graph-draft")
        for run_id, value in outputs.items()
    }

    (trend,) = (
        await resolve(
            {
                "kind": "run_trend",
                "workflow": "draft",
                "value": "output",
                "output": "title",
            }
        )
    ).sections

    assert trend.kind == "run_trend" and trend.block is not None
    assert trend.block.series[0].values == [1.0, 2.0]


@pytest.mark.asyncio
async def test_a_long_title_keeps_its_rows_left_out_note(fakes: Fakes) -> None:
    rows = [{"keyword": f"k{i}"} for i in range(21)]
    fakes.latest["graph-ideas"] = run("ideas-1", {"keywords": [rows], "topic": ["t"]})
    card = {
        "type": "table",
        "title": "T" * 120,
        "output": "keywords",
        "columns": [{"label": "Keyword", "key": "keyword"}],
    }

    (result,) = (
        await resolve({"kind": "latest_result", "workflow": "ideas", "cards": [card]})
    ).sections

    (table,) = result.blocks
    assert table.title.endswith(" · 20 of 21 rows") and len(table.title) <= 120


@pytest.mark.parametrize(
    "sections, removed, gone, kept_kind",
    [
        ([ROW_TABLE, DRAFT_FORM], 1, "draft", "latest_result"),
        (
            [{"kind": "latest_result", "workflow": "ideas", "cards": []}, BOUND_FORM],
            0,
            "ideas",
            "run_form",
        ),
    ],
)
@pytest.mark.asyncio
async def test_removing_a_section_drops_the_bindings_that_read_it_not_their_section(
    fakes: Fakes,
    sections: list[dict[str, Any]],
    removed: int,
    gone: str,
    kept_kind: str,
) -> None:
    fakes.latest["graph-ideas"] = run(
        "ideas-1", {"keywords": [KEYWORDS], "topic": ["work"]}
    )
    record = PageRecord(
        id="page-1",
        title="Posts",
        design={"title": "Posts", "sections": sections},
        revision=1,
        updated_at=NOW,
        organization_id=ORG,
    )
    store = MagicMock(
        get_page=AsyncMock(return_value=record),
        save_page_design=AsyncMock(
            side_effect=lambda _u, _p, _t, design, based_on, **_org: record.model_copy(
                update={"design": design, "revision": based_on + 1}
            )
        ),
    )

    with (
        patch.object(service, "pages_db", return_value=store),
        patch.object(service, "load_sources", AsyncMock(return_value=SOURCES)),
    ):
        page = await service.remove_section(
            "user-1", "page-1", removed, organization_id=ORG
        )

    (kept,) = page.sections
    assert kept.kind == kept_kind
    assert gone not in json.dumps(store.save_page_design.await_args.args[3])
    if kept.kind == "latest_result":
        assert kept.blocks and kept.row_runs == []

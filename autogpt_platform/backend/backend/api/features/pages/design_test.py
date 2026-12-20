from typing import Any

import pytest
from pydantic import ValidationError

import backend.blocks.io as io
from backend.api.features.library.model import LibraryAgent
from backend.data.graph import Graph, Node

from .design import PageDesign, check_design
from .sources import PageSources

# The organization every collection and page here is made in.
ORG = "org-pages-test"


def agent(
    library_id: str,
    inputs: dict[str, Any] | None = None,
    outputs: dict[str, Any] | None = None,
    required: list[str] = (),
) -> LibraryAgent:
    return LibraryAgent.model_construct(
        id=library_id,
        graph_id=f"graph-{library_id}",
        graph_version=1,
        name=library_id.title(),
        input_schema={
            "type": "object",
            "properties": inputs or {},
            "required": list(required),
        },
        output_schema={"type": "object", "properties": outputs or {}},
    )


IDEAS = agent(
    "ideas", {"topic": {"type": "string"}}, {"keywords": {"type": "array"}, "topic": {}}
)
DRAFT = agent(
    "draft", {"keyword": {"type": "string"}}, {"title": {}, "draft": {}}, ["keyword"]
)
SOURCES = PageSources(workflows={"ideas": IDEAS, "draft": DRAFT}, organization_id=ORG)


def page(*sections: dict[str, Any]) -> PageDesign:
    return PageDesign.model_validate({"title": "Posts", "sections": list(sections)})


def table(**row_action: Any) -> dict[str, Any]:
    card: dict[str, Any] = {
        "type": "table",
        "output": "keywords",
        "columns": [{"label": "Keyword", "key": "keyword"}],
    }
    if row_action:
        card["row_action"] = {"label": "Draft", "workflow": "draft", **row_action}
    return {"kind": "latest_result", "workflow": "ideas", "cards": [card]}


DRAFT_FORM = {"kind": "run_form", "workflow": "draft", "fields": [{"input": "keyword"}]}


def problems(
    design: PageDesign, sources: PageSources = SOURCES
) -> list[tuple[int, str]]:
    return [(p.section, p.message) for p in check_design(design, sources)]


def test_a_page_binding_two_workflows_correctly_has_no_problems() -> None:
    design = page(
        table(input="keyword", column="keyword"),
        {
            "kind": "run_form",
            "workflow": "draft",
            "fields": [
                {
                    "input": "keyword",
                    "from_output": {"workflow": "ideas", "output": "topic"},
                }
            ],
        },
        {
            "kind": "run_history",
            "workflow": "draft",
            "columns": [{"label": "T", "output": "title"}],
        },
        {"kind": "waiting", "workflow": "ideas"},
    )

    assert problems(design) == []
    assert design.workflow_ids() == ["ideas", "draft"]


@pytest.mark.parametrize(
    "section, expected",
    [
        (
            {"kind": "run_form", "workflow": "draft", "fields": [{"input": "nope"}]},
            "the workflow has no input named 'nope'",
        ),
        (
            {
                "kind": "run_form",
                "workflow": "ideas",
                "fields": [{"input": "topic", "default": 3}],
            },
            "the default for 'topic' does not fit that input",
        ),
        (
            {
                "kind": "run_history",
                "workflow": "draft",
                "columns": [{"label": "X", "output": "gone"}],
            },
            "the workflow has no output named 'gone'",
        ),
        (
            {"kind": "run_trend", "workflow": "draft", "value": "output"},
            "an output trend names an output",
        ),
        (
            {"kind": "recent_runs", "workflow": "deleted"},
            "its workflow is no longer available",
        ),
        (
            {"kind": "expert_status", "expert": "someone-elses"},
            "its expert is no longer available",
        ),
    ],
)
def test_a_section_that_does_not_fit_its_source_is_reported(
    section: dict[str, Any], expected: str
) -> None:
    sources = SOURCES.model_copy(
        update={
            "workflows": {**SOURCES.workflows, "deleted": None},
            "experts": {"someone-elses": None},
        }
    )
    assert problems(page(DRAFT_FORM, section), sources)[0] == (1, expected)


@pytest.mark.parametrize(
    "declared, expected",
    [
        ({"type": "array"}, "declared as array"),
        ({"anyOf": [{"type": "boolean"}, {"type": "null"}]}, "declared as boolean"),
        ({"type": "number"}, None),
        ({"type": "string"}, None),
        ({}, None),
    ],
)
def test_a_trend_on_an_output_declared_as_a_list_is_refused(
    declared: dict[str, Any], expected: str | None
) -> None:
    sources = PageSources(
        workflows={"stats": agent("stats", outputs={"n": declared})},
        organization_id=ORG,
    )
    trend = {"kind": "run_trend", "workflow": "stats", "value": "output", "output": "n"}

    found = problems(page(trend), sources)

    assert found == (
        [(0, f"a trend plots numbers; the output 'n' is {expected}")]
        if expected
        else []
    )


@pytest.mark.parametrize(
    "row_action, sections, expected",
    [
        (
            {"input": "keyword", "column": "keyword"},
            [],
            "a binding names a workflow that has no section on this page",
        ),
        (
            {"input": "keyword", "column": "missing"},
            [DRAFT_FORM],
            "the row button reads column 'missing', which the table lacks",
        ),
        (
            {"input": "nope", "column": "keyword"},
            [DRAFT_FORM],
            "the row button's workflow has no input named 'nope'",
        ),
    ],
)
def test_a_row_button_must_run_a_workflow_on_the_page_with_a_real_input(
    row_action: dict[str, Any], sections: list[dict[str, Any]], expected: str
) -> None:
    assert problems(page(table(**row_action), *sections)) == [(0, expected)]


def test_a_row_button_cannot_run_a_workflow_that_needs_another_input() -> None:
    strict = agent(
        "draft",
        {"keyword": {"type": "string"}, "language": {"type": "string"}},
        {},
        ["keyword", "language"],
    )
    form = {
        "kind": "run_form",
        "workflow": "draft",
        "fields": [{"input": "keyword"}, {"input": "language"}],
    }
    sources = PageSources(
        workflows={"ideas": IDEAS, "draft": strict}, organization_id=ORG
    )

    assert problems(page(table(input="keyword", column="keyword"), form), sources) == [
        (0, "the row button's workflow also needs 'language', which a row can't give")
    ]


def test_a_bound_field_must_read_an_output_of_a_workflow_on_the_page() -> None:
    bound = {
        "kind": "run_form",
        "workflow": "draft",
        "fields": [
            {"input": "keyword", "from_output": {"workflow": "ideas", "output": "nope"}}
        ],
    }

    assert problems(page(bound)) == [
        (0, "a binding names a workflow that has no section on this page")
    ]
    assert problems(page(bound, table())) == [
        (0, "the workflow has no output named 'nope'")
    ]


def test_a_source_that_could_not_be_read_is_not_a_design_problem() -> None:
    sources = PageSources(
        workflows={"draft": None}, failed={"draft"}, organization_id=ORG
    )

    assert problems(page(DRAFT_FORM), sources) == []


@pytest.mark.parametrize(
    "sections, message",
    [
        ([{"kind": "text", "body": "x"}] * 13, "at most 12"),
        (
            [{"kind": "schedule", "workflow": f"w{i}"} for i in range(7)],
            "at most 6 workflows",
        ),
        (
            [{"kind": "expert_status", "expert": f"e{i}"} for i in range(5)],
            "at most 4 experts",
        ),
        ([{"kind": "waiting", "workflow": "a", "expert": "b"}], "not both"),
        ([{"kind": "text", "body": "x", "html": "<b>"}], "Extra inputs"),
    ],
)
def test_the_page_limits_hold(sections: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        page(*sections)


@pytest.mark.parametrize(
    "block_name, default, fits",
    [
        ("AgentShortTextInputBlock", "AI tools", True),
        ("AgentShortTextInputBlock", 3, False),
        ("AgentNumberInputBlock", 3, True),
        ("AgentNumberInputBlock", "three", False),
        ("AgentInputBlock", "anything", True),
        ("AgentDateInputBlock", "2025-03-19", True),
        ("AgentDateInputBlock", "not-a-date", False),
        ("AgentDateInputBlock", "20250319", False),
        ("AgentTimeInputBlock", "09:30:00", True),
        ("AgentTimeInputBlock", "25:99", False),
    ],
)
def test_a_default_is_checked_against_the_input_a_real_block_declares(
    block_name: str, default: Any, fits: bool
):
    block = getattr(io, block_name)()
    node = Node(id="n1", block_id=block.id, input_default={"name": "topic"})
    graph = Graph(id="g", name="g", description="", nodes=[node], links=[])
    form = {
        "kind": "run_form",
        "workflow": "ideas",
        "fields": [{"input": "topic", "default": default}],
    }
    sources = PageSources(
        workflows={"ideas": agent("ideas", graph.input_schema["properties"])},
        organization_id=ORG,
    )

    expected = [] if fits else [(0, "the default for 'topic' does not fit that input")]
    assert problems(page(form), sources) == expected

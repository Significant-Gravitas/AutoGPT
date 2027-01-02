import pytest

from backend.blocks.mcp.client import MCPTool
from backend.copilot.capabilities.mcp_tool_search import rank_tools

UNRELATED = [
    MCPTool(name=f"other_{index}", description="Does something else.", input_schema={})
    for index in range(20)
]
LIST_PROJECTS = MCPTool(
    name="list_projects", description="Lists the account's projects.", input_schema={}
)
CREATE_PROJECT = MCPTool(
    name="create_project", description="Creates a new project.", input_schema={}
)


@pytest.mark.parametrize(
    "tools, query, expected",
    [
        ([LIST_PROJECTS], "projects", ["list_projects"]),
        (
            [LIST_PROJECTS, CREATE_PROJECT],
            "projects",
            ["list_projects", "create_project"],
        ),
        (
            [LIST_PROJECTS, CREATE_PROJECT],
            "new project",
            ["create_project", "list_projects"],
        ),
        ([LIST_PROJECTS, CREATE_PROJECT], "invoices", []),
    ],
)
def test_one_or_two_tools_match_by_the_words_they_hold(
    tools: list[MCPTool], query: str, expected: list[str]
):
    matches = rank_tools(tools, query, limit=10)

    assert [tool.name for tool in matches.hits] == expected
    assert matches.matched == len(expected)


def test_the_exact_name_comes_first_even_against_a_keyword_stuffed_description():
    tools = [
        MCPTool(name="stuffed", description="list projects " * 50, input_schema={}),
        MCPTool(name="list_folders", description="Lists folders.", input_schema={}),
        MCPTool(
            name="list_projects", description="The account's work.", input_schema={}
        ),
        *UNRELATED,
    ]

    matches = rank_tools(tools, "list projects", limit=10)

    assert [tool.name for tool in matches.hits] == [
        "list_projects",
        "stuffed",
        "list_folders",
    ]


def test_an_exact_name_comes_first_when_its_text_holds_no_query_word():
    words = [f"v{index}" for index in range(30)]
    tools = [
        MCPTool(
            name="lexical", description=f"{' '.join(words)} " * 10, input_schema={}
        ),
        MCPTool(name="".join(words), description="", input_schema={}),
        *(
            MCPTool(
                name=f"other_{index}",
                description="Does something else.",
                input_schema={},
            )
            for index in range(998)
        ),
    ]

    matches = rank_tools(tools, " ".join(words), limit=10)

    assert [tool.name for tool in matches.hits] == ["".join(words), "lexical"]


def test_a_word_as_written_ranks_above_its_synonym():
    tools = [
        MCPTool(name="letters", description="Posts a letter by mail.", input_schema={}),
        MCPTool(
            name="messages", description="Sends a message by email.", input_schema={}
        ),
    ]

    matches = rank_tools(tools, "email", limit=10)

    assert [tool.name for tool in matches.hits] == ["messages", "letters"]
    assert matches.matched == 2


def test_tools_that_match_alike_keep_the_servers_order():
    tools = [
        *UNRELATED,
        *(
            MCPTool(
                name=f"render_{suffix}", description="Renders a frame.", input_schema={}
            )
            for suffix in ("north", "south", "east")
        ),
    ]

    matches = rank_tools(tools, "render frame", limit=2)

    assert [tool.name for tool in matches.hits] == ["render_north", "render_south"]
    assert matches.matched == 3

from backend.blocks.mcp.client import MCPTool
from backend.copilot.capabilities.mcp_tool_search import rank_tools

UNRELATED = [
    MCPTool(name=f"other_{index}", description="Does something else.", input_schema={})
    for index in range(20)
]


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

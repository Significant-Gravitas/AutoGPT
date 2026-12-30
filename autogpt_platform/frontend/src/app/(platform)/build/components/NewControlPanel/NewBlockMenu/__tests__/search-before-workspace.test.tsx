import {
  getGetV2GetBuilderIntegrationProvidersMockHandler,
  getGetV2GetBuilderItemCountsMockHandler,
  getGetV2GetBuilderSuggestionsMockHandler,
} from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV2BuilderSearchMockHandler } from "@/app/api/__generated__/endpoints/store/store.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import type { SearchResponse } from "@/app/api/__generated__/models/searchResponse";
import { useBlockMenuStore } from "@/app/(platform)/build/stores/blockMenuStore";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
} from "@/tests/integrations/test-utils";
import { beforeEach, describe, expect, test, vi } from "vitest";

import { BlockMenuContent } from "../BlockMenuContent/BlockMenuContent";

// The builder renders before the workspace has loaded, so a person can open
// the block menu and search while it loads.

vi.mock("../hooks/useAddBlockToBuilder", () => ({
  useAddBlockToBuilder: () => ({ addBlockWithPlacement: vi.fn() }),
}));

const SEARCH_BOX = "Blocks, Workflows, Integrations or Keywords...";

const mcpToolBlock = {
  id: "mcp-tool-block",
  name: "MCPToolBlock",
  description: "Connect to any MCP server and execute its tools.",
  inputSchema: {},
  outputSchema: {},
  costs: [],
  categories: [],
  contributors: [],
  staticOutput: false,
  uiType: "MCP Tool",
} as unknown as BlockInfo;

function searchResults(items: BlockInfo[]): SearchResponse {
  return {
    items,
    search_id: "search-1",
    total_items: {
      blocks: items.length,
      integrations: 0,
      marketplace_agents: 0,
      my_agents: 0,
    },
    pagination: {
      total_items: items.length,
      total_pages: 1,
      current_page: 1,
      page_size: 8,
    },
  } as SearchResponse;
}

function loadPersonalWorkspace() {
  act(() => {
    useOrgTeamStore.getState().setPersonalScope(
      {
        id: "personal-org",
        name: "Personal",
        slug: "personal",
        avatarUrl: null,
        isPersonal: true,
        memberCount: 1,
      },
      {
        id: "default-team",
        name: "Default",
        slug: null,
        isDefault: true,
        joinPolicy: "INVITE_ONLY",
        orgId: "personal-org",
      },
    );
  });
}

beforeEach(() => {
  server.use(
    // Only the search typed finds the block.
    getGetV2BuilderSearchMockHandler(({ request }) =>
      new URL(request.url).searchParams.get("search_query") === "MCP Tool"
        ? searchResults([mcpToolBlock])
        : searchResults([]),
    ),
    getGetV2GetBuilderSuggestionsMockHandler({
      recent_searches: [],
      providers: [],
      top_blocks: [],
    }),
    getGetV2GetBuilderItemCountsMockHandler({
      all_blocks: 1,
      input_blocks: 0,
      action_blocks: 1,
      output_blocks: 0,
      integrations: 0,
      marketplace_agents: 0,
      my_agents: 0,
    }),
    getGetV2GetBuilderIntegrationProvidersMockHandler({
      providers: [],
      pagination: {
        total_items: 0,
        total_pages: 0,
        current_page: 1,
        page_size: 10,
      },
    }),
  );
  useBlockMenuStore.setState({
    searchQuery: "",
    searchId: undefined,
    filters: [],
    creators: [],
    creators_list: [],
  });
  useOrgTeamStore.setState({
    activeOrgID: null,
    activeTeamID: null,
    orgs: [],
    teams: [],
    isLoaded: false,
  });
});

describe("searching the block menu while the workspace loads", () => {
  test("a search typed just before the workspace loads still runs", async () => {
    render(<BlockMenuContent />);

    fireEvent.change(screen.getByPlaceholderText(SEARCH_BOX), {
      target: { value: "MCP Tool" },
    });
    // Inside the search box's debounce, as the MCP journey's search was.
    loadPersonalWorkspace();

    expect(
      await screen.findByRole("button", { name: /^MCP Tool/ }),
    ).toBeDefined();
  });

  test("a search waiting for the workspace shows it is loading, not that nothing matched", async () => {
    useBlockMenuStore.setState({ searchQuery: "MCP Tool" });
    render(<BlockMenuContent />);

    expect(await screen.findByText("Search results")).toBeDefined();
    expect(screen.queryByText("No match found")).toBeNull();

    loadPersonalWorkspace();

    expect(
      await screen.findByRole("button", { name: /^MCP Tool/ }),
    ).toBeDefined();
    expect(screen.queryByText("No match found")).toBeNull();
  });
});

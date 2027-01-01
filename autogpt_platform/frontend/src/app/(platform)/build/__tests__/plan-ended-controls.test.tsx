import {
  getGetV2GetSessionMockHandler,
  getGetV2ListChatTransportsMockHandler,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetV2GetBuilderSuggestionsMockHandler } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV1GetSpecificGraphResponseMock200 } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentByGraphIdMockHandler,
  getGetV2GetLibraryAgentByGraphIdResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getGetV2ListStoreAgentsMockHandler,
  getGetV2ListStoreAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import { getV2GetOrganizationPlan } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getGetV2GetOrganizationPlanMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { planStatus, workInAcme } from "@/tests/integrations/org-plan-status";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { useQueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { ReactFlowProvider } from "@xyflow/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { BuilderChatPanel } from "../components/BuilderChatPanel/BuilderChatPanel";
import { BlockMenuContent } from "../components/NewControlPanel/NewBlockMenu/BlockMenuContent/BlockMenuContent";
import { DefaultStateType } from "../components/NewControlPanel/NewBlockMenu/types";
import { ReadOnlyControls } from "../components/ReadOnlyControls/ReadOnlyControls";
import { Block } from "../components/NewControlPanel/NewBlockMenu/Block";
import { useBlockMenuStore } from "../stores/blockMenuStore";
import { useGraphStore } from "../stores/graphStore";
import { WorkOffReasonContext } from "../WorkOffReasonContext";

// What else in the builder the server refuses once the plan of the workflow's
// organization has stopped: each is off and says why, and none is sent.

const REASON = "Read-only until Acme's plan is renewed";
const BLOCK: BlockInfo = {
  id: "block-1",
  name: "SendEmailBlock",
  description: "",
  inputSchema: {},
  outputSchema: {},
  costs: [],
  categories: [],
  contributors: [],
  staticOutput: false,
  uiType: "Standard",
};

let plan: OrgPlanStatus;
let refused: string[];

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  plan = planStatus({ state: "ended" });
  refused = [];
  workInAcme(() => plan);
  useOrgTeamStore.setState({
    isOrgOpen: true,
    teams: [
      {
        id: "team-general",
        name: "General",
        slug: "general",
        isDefault: true,
        joinPolicy: "OPEN",
        orgId: "org-acme",
      },
    ],
  });
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.useRealTimers();
  useBlockMenuStore.getState().reset();
  useGraphStore.getState().reset();
});

function refuse(method: "get" | "post" | "put", path: string) {
  server.use(
    http[method](path, () => {
      refused.push(path);
      return HttpResponse.json({ detail: "refused" }, { status: 402 });
    }),
  );
}

// Sent after a press and through the same client, so what the press sent has
// landed by then.
async function anotherRequestLanded() {
  await act(async () => {
    await getV2GetOrganizationPlan("org-acme");
    await getV2GetOrganizationPlan("org-acme");
  });
}

// Reads the plan again, as the app does when a boundary passes.
function ReadPlanAgain() {
  const queryClient = useQueryClient();
  return (
    <button type="button" onClick={() => void queryClient.invalidateQueries()}>
      Read the plan again
    </button>
  );
}

function show(children: ReactNode) {
  render(
    <NuqsTestingAdapter searchParams="?flowID=graph-1" hasMemory>
      <ReactFlowProvider>{children}</ReactFlowProvider>
      <ReadPlanAgain />
    </NuqsTestingAdapter>,
  );
}

test("a read-only workflow can't be duplicated, and a line says why", async () => {
  refuse("post", "*/api/library/agents/:id/fork");
  server.use(
    getGetV2GetLibraryAgentByGraphIdMockHandler(
      getGetV2GetLibraryAgentByGraphIdResponseMock({ id: "lib-1" }),
    ),
  );
  show(<ReadOnlyControls startsFromTrigger={false} />);

  const notice = await screen.findByTestId("builder-plan-notice");
  await waitFor(() =>
    expect(notice.textContent).toBe(
      "Acme's plan ended on Jan 15. It's read-only for now, and everything is saved. Ask Dana to renew",
    ),
  );
  const duplicate = screen.getByRole("button", { name: "Duplicate" });
  expect((duplicate as HTMLButtonElement).disabled).toBe(true);
  expect(
    screen.queryByRole("combobox", { name: "Duplicate into team" }),
  ).toBeNull();
  fireEvent.click(duplicate);
  await anotherRequestLanded();
  expect(refused).toEqual([]);

  act(() => duplicate.parentElement?.focus());
  expect((await screen.findByRole("tooltip")).textContent).toBe(REASON);
});

describe("the block menu", () => {
  test("a Marketplace workflow can't be added, and its page still opens", async () => {
    // Adding one looks it up first. Nothing else is in its way: the workflow it
    // would go into is loaded.
    refuse("get", "*/api/store/agents/:creator/:slug");
    useGraphStore.setState({
      loadedGraph: getGetV1GetSpecificGraphResponseMock200({ id: "graph-1" }),
    });
    const [agent] = getGetV2ListStoreAgentsResponseMock().agents;
    server.use(
      getGetV2ListStoreAgentsMockHandler({
        agents: [
          {
            ...agent,
            agent_name: "News reader",
            creator: "dana",
            slug: "news-reader",
            agent_image: "",
          },
        ],
        pagination: {
          current_page: 1,
          total_pages: 1,
          total_items: 1,
          page_size: 10,
        },
      }),
    );
    useBlockMenuStore
      .getState()
      .setDefaultState(DefaultStateType.MARKETPLACE_AGENTS);
    show(<BlockMenuContent />);

    await waitFor(() =>
      expect(
        screen
          .getByRole("button", { name: /^News reader/ })
          .getAttribute("aria-disabled"),
      ).toBe("true"),
    );
    const off = screen.getByRole("button", { name: /^News reader/ });
    fireEvent.click(off);
    await anotherRequestLanded();
    expect(refused).toEqual([]);
    expect(
      screen.getByRole("link", { name: "Workflow page" }).getAttribute("href"),
    ).toBe("/marketplace/agent/dana/news-reader");

    act(() => off.focus());
    expect((await screen.findByRole("tooltip")).textContent).toBe(REASON);
  });

  test("the MCP block, which starts with connecting a server, is off", async () => {
    show(
      <WorkOffReasonContext value={REASON}>
        <Block title="MCP Tool" blockData={{ ...BLOCK, uiType: "MCP Tool" }} />
        <Block title="Send Email" blockData={BLOCK} />
      </WorkOffReasonContext>,
    );

    const mcp = screen.getByRole<HTMLButtonElement>("button", {
      name: /^MCP Tool/,
    });
    expect(mcp.disabled).toBe(true);
    fireEvent.click(mcp);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(
      screen.getByRole<HTMLButtonElement>("button", { name: /^Send Email/ })
        .disabled,
    ).toBe(false);

    act(() => mcp.parentElement?.focus());
    expect((await screen.findByRole("tooltip")).textContent).toBe(REASON);
  });

  test("the search is off and says why, and earlier searches aren't offered", async () => {
    refuse("get", "*/api/builder/search");
    server.use(
      getGetV2GetBuilderSuggestionsMockHandler({
        recent_searches: [{ search_query: "gmail", search_id: "search-1" }],
        providers: ["github"],
        top_blocks: [],
      }),
    );
    show(<BlockMenuContent />);

    const search = await screen.findByPlaceholderText(
      "Search starts again when the plan is renewed",
    );
    expect((search as HTMLInputElement).disabled).toBe(true);
    act(() => search.parentElement?.focus());
    expect((await screen.findByRole("tooltip")).textContent).toBe(REASON);
    // Comes with the same answer as the earlier searches.
    await screen.findByText("Github");
    expect(screen.queryByText("Recent searches")).toBeNull();

    // A search typed before the plan stopped isn't asked again.
    act(() => useBlockMenuStore.getState().setSearchQuery("gmail"));
    await anotherRequestLanded();
    expect(screen.queryByText("Search results")).toBeNull();
    expect(refused).toEqual([]);
  });
});

test.each([
  ["none", "Search starts when Acme has a plan"],
  ["canceled", "Search starts again when Acme has a plan"],
] as const)(
  "with a plan that is %s the search says it needs one",
  async (state, hint) => {
    server.use(
      getGetV2GetOrganizationPlanMockHandler({
        org_id: "org-acme",
        state,
        tier: null,
        ends_at: null,
        full_access_until: null,
        seats: null,
        seats_in_use: null,
        owner_name: "Dana",
        can_renew: false,
      }),
    );
    show(<BlockMenuContent />);
    expect(await screen.findByPlaceholderText(hint)).toBeDefined();
  },
);

test("a builder chat open when the plan stops stays to read and takes nothing new", async () => {
  plan = planStatus({ state: "ending" });
  server.use(
    getGetV2ListChatTransportsMockHandler({
      transports: [
        {
          auth_provider: "platform",
          credential_id: null,
          label: "Chat",
          available: true,
          default: true,
        },
      ],
    }),
    http.post("*/api/chat/sessions", () =>
      HttpResponse.json({
        id: "session-1",
        created_at: "2027-01-05T00:00:00Z",
        user_id: "user-1",
      }),
    ),
    getGetV2GetSessionMockHandler({
      id: "session-1",
      created_at: "2027-01-05T00:00:00Z",
      updated_at: "2027-01-05T00:00:00Z",
      user_id: "user-1",
      messages: [
        { role: "user", content: "Add a Gmail block", sequence: 1 },
        { role: "assistant", content: "Done, it is there.", sequence: 2 },
      ],
    }),
  );
  show(<BuilderChatPanel />);
  fireEvent.click(screen.getByRole("button", { name: "Chat with builder" }));
  await screen.findByPlaceholderText(
    "Ask the builder to edit or run this workflow…",
  );
  await screen.findByText("Done, it is there.");
  const box = screen.getByPlaceholderText(
    "Ask the builder to edit or run this workflow…",
  );
  fireEvent.change(box, {
    target: { value: "And a subject line" },
  });

  plan = planStatus({ state: "ended" });
  fireEvent.click(screen.getByRole("button", { name: "Read the plan again" }));

  const composer = await screen.findByPlaceholderText(
    "Chats start again when the plan is renewed",
  );
  expect((composer as HTMLTextAreaElement).disabled).toBe(true);
  // What was typed stays in the box; the hint only shows in an empty one.
  expect((composer as HTMLTextAreaElement).value).toBe("And a subject line");
  expect(
    await screen.findByText(
      "Acme's plan ended on Jan 15. This chat is open to read, and everything is saved.",
    ),
  ).toBeDefined();
  expect(screen.getByText("Done, it is there.")).toBeDefined();

  // Closed, it can be opened again: it needs nothing from the server.
  fireEvent.click(screen.getByRole("button", { name: "Close chat" }));
  fireEvent.click(screen.getByRole("button", { name: "Chat with builder" }));
  expect(await screen.findByText("Done, it is there.")).toBeDefined();
});

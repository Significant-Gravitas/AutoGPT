import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV2ListGrantsSharedWithMyTeamsMockHandler200 } from "@/app/api/__generated__/endpoints/grants/grants.msw";
import {
  getGetV1GetSpecificGraphMockHandler200,
  getGetV1GetSpecificGraphResponseMock200,
  getGetV1ListUserGraphsMockHandler200,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { server } from "@/mocks/mock-server";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { getBuilderHref } from "@/services/org-team/builder";
import {
  ACME,
  PERSONAL,
  planStatus,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { http, HttpResponse, type RequestHandler } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, test, vi } from "vitest";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import BuilderPage from "../page";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useHistoryStore } from "../stores/historyStore";
import { useNodeStore } from "../stores/nodeStore";
import { useOrgTeamStore } from "@/services/org-team/store";

// The builder as the "Shared with your teams" card opens it, for someone who
// can't change the workflow: a share to run it can be run, one to view it
// can't, and neither offers Duplicate, which the server refuses.

const USER_ID = "user-1";
const GRAPH_ID = "graph-1";
const DESIGN = "team-design";

const signedIn = vi.hoisted(() => ({ waits: null as Promise<void> | null }));

vi.mock("@/lib/auth/hooks/useAuth", async () => {
  const { useEffect, useState } = await import("react");
  return {
    // Known at once, unless a test holds it back.
    useAuth: () => {
      const [isUserLoading, setIsUserLoading] = useState(
        signedIn.waits !== null,
      );
      useEffect(() => {
        void signedIn.waits?.then(() => setIsUserLoading(false));
      }, []);
      return {
        user: isUserLoading
          ? null
          : { id: "user-1", email: "builder@example.com" },
        isUserLoading,
        isLoggedIn: !isUserLoading,
      };
    },
  };
});

// The websocket only reports run progress; a stand-in keeps the real client
// from opening one.
vi.mock("@/lib/autogpt-server-api/context", () => {
  const api = {
    connectWebSocket: () => Promise.resolve(),
    disconnectWebSocket: () => undefined,
    onWebSocketMessage: () => () => undefined,
    onWebSocketConnect: () => () => undefined,
    onWebSocketDisconnect: () => () => undefined,
    subscribeToGraphExecution: () => Promise.resolve(),
  };
  return {
    BackendAPIProvider: ({ children }: { children: unknown }) => children,
    useBackendAPI: () => api,
  };
});

// IndexedDB does not exist in happy-dom
vi.mock("@/lib/dexie/db", () => ({
  DRAFT_EXPIRY_MS: 24 * 60 * 60 * 1000,
  db: {
    drafts: {
      put: async () => undefined,
      get: async () => undefined,
      delete: async () => undefined,
    },
  },
  cleanupExpiredDrafts: async () => 0,
}));

const STORE_VALUE_BLOCK: BlockInfo = {
  id: "1ff065e9-88e8-4358-9d82-8dc91f622ba9",
  name: "Store Value",
  description: "Forwards its input as its output.",
  inputSchema: {
    type: "object",
    properties: { input: { title: "Input", type: "string" } },
  },
  outputSchema: { type: "object", properties: { output: { title: "Output" } } },
  costs: [],
  categories: [],
  contributors: [],
  staticOutput: true,
  uiType: "Standard",
};

// What the server sends someone who doesn't own the workflow.
const SHARED_COPY = getGetV1GetSpecificGraphResponseMock200({
  id: GRAPH_ID,
  version: 3,
  is_active: true,
  name: "Weekly report",
  description: "",
  user_id: "",
  owner_type: "TEAM",
  organization_id: null,
  team_id: null,
  nodes: [
    {
      id: "c019852e-7d1c-4d6e-9a43-0f3b8a2e5d11",
      block_id: STORE_VALUE_BLOCK.id,
      // The builder writes the block's defaults in, so a save would see a
      // change here.
      input_default: {},
      metadata: { position: { x: 0, y: 0 } },
      graph_id: GRAPH_ID,
      graph_version: 3,
      input_links: [],
      output_links: [],
    },
  ],
  links: [],
  sub_graphs: [],
  input_schema: { type: "object", properties: {} },
  output_schema: { type: "object", properties: {} },
  credentials_input_schema: { type: "object", properties: {} },
  has_external_trigger: false,
  has_human_in_the_loop: false,
  trigger_setup_info: null,
});

const GRANT: ReceivedGrantResponse = {
  id: "grant-1",
  agent_graph_id: GRAPH_ID,
  agent_graph_version: 3,
  follow_latest: false,
  principal_id: DESIGN,
  capability: "EXECUTE",
  credential_mode: "CONSUMER",
  graph_name: "Weekly report",
  graph_description: null,
  created_at: new Date("2026-12-01T00:00:00Z"),
};

const LOAD_WAIT = { timeout: 10_000 };

/** The builder's address, once the page has changed it. */
let address = "";
const linkIsUsed = () =>
  waitFor(() => {
    expect(address).toContain("flowID=");
    expect(address).not.toContain("run=");
  }, LOAD_WAIT);

/** Something a test holds back. The end of the test lets it go too. */
let letGo = () => {};
function heldBack() {
  return new Promise<void>((resolve) => (letGo = resolve));
}

const workflowIsLoaded = () =>
  waitFor(
    () => expect(useGraphStore.getState().loadedGraph).not.toBeNull(),
    LOAD_WAIT,
  );
const runDialogs = () =>
  screen.queryAllByRole("button", { name: "Manual Run" });

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  setTabIntroSeen("build", USER_ID);
});

afterEach(() => {
  letGo();
  signedIn.waits = null;
  address = "";
  useNodeStore.getState().setNodes([]);
  useNodeStore.getState().setNodeCounter(0);
  useEdgeStore.getState().setEdges([]);
  useGraphStore.getState().reset();
  useHistoryStore.getState().clear();
  vi.unstubAllEnvs();
  vi.useRealTimers();
});

/** The plan's status, held back until `letGo`. */
function heldPlan(state: "ended" | "none") {
  const told = heldBack();
  let isAsked = false;
  return {
    isAsked: () => isAsked,
    answer: http.get("/api/proxy/api/orgs/:orgID/plan-status", async () => {
      isAsked = true;
      await told;
      return HttpResponse.json(planStatus({ state }));
    }),
  };
}

function openFromTheCard(
  grants: ReceivedGrantResponse[],
  {
    opensRunDialog = false,
    plan = planStatus({ state: "none" }),
    answers = [],
    teamId = DESIGN,
    knowsOrganizations = true,
  }: {
    opensRunDialog?: boolean;
    plan?: ReturnType<typeof planStatus>;
    /** What the server answers otherwise than here. */
    answers?: RequestHandler[];
    teamId?: string | null;
    /** Whether the person's organizations are loaded already. */
    knowsOrganizations?: boolean;
  } = {},
) {
  const runs: {
    version: string;
    orgID: string | null;
    teamID: string | null;
  }[] = [];
  const saves: string[] = [];
  workInAcme(plan);
  if (!knowsOrganizations)
    useOrgTeamStore.setState({ orgs: [], isLoaded: false });
  server.use(
    getGetV1GetSpecificGraphMockHandler200(SHARED_COPY),
    getGetV2GetSpecificBlocksMockHandler200([STORE_VALUE_BLOCK]),
    getGetV1ListUserGraphsMockHandler200([]),
    getGetV2ListGrantsSharedWithMyTeamsMockHandler200(grants),
    http.post(
      `/api/proxy/api/graphs/${GRAPH_ID}/execute/:version`,
      ({ params, request }) => {
        runs.push({
          version: String(params.version),
          orgID: request.headers.get("X-Org-Id"),
          teamID: request.headers.get("X-Team-Id"),
        });
        return HttpResponse.json({ id: "run-1" });
      },
    ),
    http.put(`/api/proxy/api/graphs/${GRAPH_ID}`, () => {
      saves.push(GRAPH_ID);
      return HttpResponse.json({ detail: "not found" }, { status: 404 });
    }),
  );
  server.use(...answers);
  const href = getBuilderHref({
    graphId: GRAPH_ID,
    graphVersion: 3,
    organizationId: ACME.id,
    teamId,
    opensRunDialog,
  });
  render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <NuqsTestingAdapter
        searchParams={href.slice(href.indexOf("?"))}
        hasMemory
        onUrlUpdate={({ queryString }) => {
          address = queryString;
        }}
        resetUrlUpdateQueueOnMount={false}
      >
        <OnboardingProvider>
          <TooltipProvider>
            <BuilderPage />
          </TooltipProvider>
        </OnboardingProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );
  return { runs, saves };
}

test("a workflow shared to run is run as it is, in the team it's shared with", async () => {
  const { runs, saves } = openFromTheCard([GRANT]);
  await screen.findByText(
    /This workflow is shared with your team to run\./,
    undefined,
    LOAD_WAIT,
  );

  fireEvent.click(await screen.findByRole("button", { name: "Run workflow" }));

  await waitFor(() =>
    expect(runs).toEqual([{ version: "3", orgID: ACME.id, teamID: DESIGN }]),
  );
  expect(saves).toEqual([]);
  expect(screen.queryByRole("button", { name: "Duplicate" })).toBeNull();
  expect(
    screen.queryByRole("button", { name: "Schedule Workflow" }),
  ).toBeNull();
});

describe("a company-wide workflow, for a member who may not change it", () => {
  function openCompanyWide(block: BlockInfo = STORE_VALUE_BLOCK) {
    useAuthStore.setState({ user: { id: USER_ID } as User });
    return openFromTheCard([], {
      teamId: null,
      answers: [
        getGetV1GetSpecificGraphMockHandler200({
          ...SHARED_COPY,
          owner_type: "ORG",
          organization_id: ACME.id,
        }),
        getGetV2GetSpecificBlocksMockHandler200([block]),
        http.get(`*/api/orgs/${ACME.id}/members`, () =>
          HttpResponse.json([
            { id: "m-1", user_id: USER_ID, is_owner: false, is_admin: false },
          ]),
        ),
      ],
    });
  }

  it("runs as it is, and can be scheduled but not published", async () => {
    const { runs, saves } = openCompanyWide();
    await screen.findByText(
      /This workflow belongs to all of Acme\./,
      undefined,
      LOAD_WAIT,
    );

    fireEvent.click(
      await screen.findByRole("button", { name: "Run workflow" }),
    );
    await waitFor(() =>
      expect(runs).toEqual([{ version: "3", orgID: ACME.id, teamID: null }]),
    );
    fireEvent.click(screen.getByRole("button", { name: "Schedule Workflow" }));
    expect(await screen.findByLabelText("Schedule Name")).toBeDefined();
    expect(saves).toEqual([]);
    expect(
      screen.queryByRole("button", { name: "Publish to Marketplace" }),
    ).toBeNull();
  });

  it("says why it can't be run from here when it starts from a trigger", async () => {
    openCompanyWide({ ...STORE_VALUE_BLOCK, uiType: "Webhook" });

    expect(
      await screen.findByText(
        /It starts from a trigger, so you can't run it from here\./,
        undefined,
        LOAD_WAIT,
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Run workflow" })).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Schedule Workflow" }),
    ).toBeNull();
  });
});

test("a workflow shared to view offers neither a run nor a copy", async () => {
  openFromTheCard([{ ...GRANT, capability: "VIEW" }]);

  await screen.findByText(
    /This workflow is shared with your team to view\./,
    undefined,
    LOAD_WAIT,
  );

  expect(screen.queryByRole("button", { name: "Run workflow" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Duplicate" })).toBeNull();
});

test("a share of another version doesn't offer to run this one", async () => {
  openFromTheCard([{ ...GRANT, agent_graph_version: 2 }]);

  await screen.findByText(
    /Another version of it is the one shared with your team\./,
    undefined,
    LOAD_WAIT,
  );

  expect(screen.queryByRole("button", { name: "Run workflow" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Duplicate" })).toBeNull();
});

test("a share with another team doesn't make it theirs to run here", async () => {
  openFromTheCard([{ ...GRANT, principal_id: "team-other" }]);

  await screen.findByRole("button", { name: "Duplicate" }, LOAD_WAIT);

  expect(screen.queryByRole("button", { name: "Run workflow" })).toBeNull();
});

test("a share that couldn't be checked is checked again, not taken for none", async () => {
  openFromTheCard([]);
  let isDown = true;
  server.use(
    http.get("/api/proxy/api/orgs/:orgID/grants/received", () =>
      isDown
        ? HttpResponse.json({ detail: "down" }, { status: 500 })
        : HttpResponse.json([GRANT]),
    ),
  );

  const retry = await screen.findByRole(
    "button",
    { name: "Try again" },
    LOAD_WAIT,
  );
  expect(screen.queryByRole("button", { name: "Duplicate" })).toBeNull();
  isDown = false;
  fireEvent.click(retry);

  expect(
    await screen.findByRole("button", { name: "Run workflow" }),
  ).toBeDefined();
});

describe("opened with Run, from the list of what was shared", () => {
  it("opens the run dialog, and runs only once it is pressed there", async () => {
    const { runs, saves } = openFromTheCard([GRANT], { opensRunDialog: true });

    const run = await screen.findByRole(
      "button",
      { name: "Manual Run" },
      LOAD_WAIT,
    );
    expect(runs).toEqual([]);
    await linkIsUsed();

    fireEvent.click(run);
    await waitFor(() =>
      expect(runs).toEqual([{ version: "3", orgID: ACME.id, teamID: DESIGN }]),
    );
    expect(saves).toEqual([]);
  });

  it("opens no dialog for a workflow shared to view", async () => {
    const { runs } = openFromTheCard([{ ...GRANT, capability: "VIEW" }], {
      opensRunDialog: true,
    });

    await screen.findByText(
      /This workflow is shared with your team to view\./,
      undefined,
      LOAD_WAIT,
    );
    await linkIsUsed();
    expect(screen.queryByRole("button", { name: "Manual Run" })).toBeNull();
    expect(runs).toEqual([]);
  });

  it("opens no dialog once the organization's plan has ended", async () => {
    openFromTheCard([GRANT], {
      opensRunDialog: true,
      plan: planStatus({ state: "ended" }),
    });

    await linkIsUsed();
    await screen.findByTestId("builder-plan-notice", undefined, LOAD_WAIT);
    expect(
      screen
        .getByRole("button", { name: "Run workflow" })
        .hasAttribute("disabled"),
    ).toBe(true);
    expect(screen.queryByRole("button", { name: "Manual Run" })).toBeNull();
  });

  it.each([
    ["has ended", "ended" as const, 0],
    ["goes on", "none" as const, 1],
  ])(
    "waits to hear whether the plan has ended, when it %s",
    async (_what, state, dialogs) => {
      const plan = heldPlan(state);
      openFromTheCard([GRANT], {
        opensRunDialog: true,
        answers: [plan.answer],
      });

      await screen.findByRole("button", { name: "Run workflow" }, LOAD_WAIT);
      await workflowIsLoaded();
      await waitFor(() => expect(plan.isAsked()).toBe(true));
      expect(runDialogs()).toHaveLength(0);

      letGo();
      await linkIsUsed();
      await waitFor(() => expect(runDialogs()).toHaveLength(dialogs));
    },
  );

  it("opens no dialog on an ended plan while a run is still going", async () => {
    const plan = heldPlan("ended");
    openFromTheCard([GRANT], { opensRunDialog: true, answers: [plan.answer] });
    await screen.findByRole("button", { name: "Run workflow" }, LOAD_WAIT);
    await workflowIsLoaded();
    act(() => useGraphStore.setState({ isGraphRunning: true }));

    letGo();
    await linkIsUsed();
    expect(screen.getByRole("button", { name: "Stop workflow" })).toBeDefined();
    expect(runDialogs()).toHaveLength(0);
  });

  it("waits for the organizations, without which an ended plan looks like none", async () => {
    openFromTheCard([GRANT], {
      opensRunDialog: true,
      plan: planStatus({ state: "ended" }),
      knowsOrganizations: false,
    });
    await screen.findByRole("button", { name: "Run workflow" }, LOAD_WAIT);
    await workflowIsLoaded();
    expect(runDialogs()).toHaveLength(0);

    act(() =>
      useOrgTeamStore.setState({ orgs: [PERSONAL, ACME], isLoaded: true }),
    );
    await linkIsUsed();
    expect(
      await screen.findByTestId("builder-plan-notice", undefined, LOAD_WAIT),
    ).toBeDefined();
    expect(runDialogs()).toHaveLength(0);
  });

  it.each([
    ["shared with their team", {}, /It starts from a trigger/],
    [
      "their own",
      { user_id: USER_ID, owner_type: "USER" as const },
      /You are building a Trigger Workflow/,
    ],
  ])(
    "drops the link for a workflow that starts by itself, %s",
    async (_whose, owner, words) => {
      openFromTheCard([GRANT], {
        opensRunDialog: true,
        answers: [
          getGetV1GetSpecificGraphMockHandler200({ ...SHARED_COPY, ...owner }),
          getGetV2GetSpecificBlocksMockHandler200([
            { ...STORE_VALUE_BLOCK, uiType: "Webhook" },
          ]),
        ],
      });

      await screen.findByText(words, undefined, LOAD_WAIT);
      await linkIsUsed();
      expect(runDialogs()).toHaveLength(0);
      expect(screen.queryByRole("button", { name: "Run workflow" })).toBeNull();
    },
  );

  it("still opens the dialog when the workflow loads before the person is known", async () => {
    signedIn.waits = heldBack();
    openFromTheCard([GRANT], { opensRunDialog: true });
    await screen.findByRole("button", { name: "Run workflow" }, LOAD_WAIT);
    await workflowIsLoaded();

    letGo();
    await screen.findByText(
      /This workflow is shared with your team to run\./,
      undefined,
      LOAD_WAIT,
    );
    expect(
      await screen.findByRole("button", { name: "Manual Run" }),
    ).toBeDefined();
  });

  it("opens the dialog for somebody who may change the workflow too", async () => {
    openFromTheCard([GRANT], {
      opensRunDialog: true,
      answers: [
        getGetV1GetSpecificGraphMockHandler200({
          ...SHARED_COPY,
          user_id: USER_ID,
          owner_type: "USER",
        }),
      ],
    });

    expect(
      await screen.findByRole("button", { name: "Manual Run" }, LOAD_WAIT),
    ).toBeDefined();
    expect(screen.queryByText(/This workflow is shared/)).toBeNull();
  });

  it("opens no dialog when only looking inside", async () => {
    openFromTheCard([GRANT]);

    await screen.findByRole("button", { name: "Run workflow" }, LOAD_WAIT);
    await waitFor(() =>
      expect(useGraphStore.getState().loadedGraph).not.toBeNull(),
    );
    expect(screen.queryByRole("button", { name: "Manual Run" })).toBeNull();
  });
});

test("the bar names whose connections a shared run uses", async () => {
  openFromTheCard([GRANT]);

  expect(
    await screen.findByText(
      /It runs with your own connections, or ones your team or Acme lets you use\./,
      undefined,
      LOAD_WAIT,
    ),
  ).toBeDefined();
});

test.each([
  ["Elena Petrova", /To run it, ask Elena for run access\./],
  [null, /To run it, ask whoever shared it for run access\./],
])("someone who may only view is told whom to ask: %s", async (name, words) => {
  openFromTheCard([{ ...GRANT, capability: "VIEW", shared_by_name: name }]);

  expect(await screen.findByText(words, undefined, LOAD_WAIT)).toBeDefined();
});

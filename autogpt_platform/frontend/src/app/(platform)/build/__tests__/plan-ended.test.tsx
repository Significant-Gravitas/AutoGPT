import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import {
  getGetV1GetSpecificGraphMockHandler200,
  getGetV1GetSpecificGraphResponseMock200,
  getGetV1ListUserGraphsMockHandler200,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { RENEW_PLAN_URL } from "@/services/org-team/plan-status";
import {
  PlanStateProbe,
  planStatus,
  READ_ONLY_REASON,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import BuilderPage from "../page";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useHistoryStore } from "../stores/historyStore";
import { useNodeStore } from "../stores/nodeStore";

// Once the plan of a workflow's organization has ended, the builder still
// opens it, says it is read-only, and turns off Run, Simulate and Schedule.

const USER_ID = "user-1";
const GRAPH_ID = "graph-1";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "builder@example.com" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));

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

const SAVED_WORKFLOW = getGetV1GetSpecificGraphResponseMock200({
  id: GRAPH_ID,
  version: 1,
  is_active: true,
  name: "Weekly report",
  description: "",
  user_id: USER_ID,
  owner_type: "USER",
  nodes: [
    {
      id: "c019852e-7d1c-4d6e-9a43-0f3b8a2e5d11",
      block_id: STORE_VALUE_BLOCK.id,
      input_default: { input: "hello" },
      metadata: { position: { x: 0, y: 0 } },
      graph_id: GRAPH_ID,
      graph_version: 1,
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
  has_sensitive_action: false,
  trigger_setup_info: null,
});

beforeEach(() => {
  setTabIntroSeen("build", USER_ID);
});

afterEach(() => {
  useNodeStore.getState().setNodes([]);
  useNodeStore.getState().setNodeCounter(0);
  useEdgeStore.getState().setEdges([]);
  useGraphStore.getState().reset();
  useHistoryStore.getState().clear();
  vi.useRealTimers();
});

// Acme, whose plan is where `status` says, is the open organization, so the
// builder works in it. The person can't renew it unless `status` says so.
function openWorkflowInAcme(status: Partial<OrgPlanStatus>) {
  workInAcme(planStatus(status));
  server.use(
    getGetV1GetSpecificGraphMockHandler200(SAVED_WORKFLOW),
    getGetV2GetSpecificBlocksMockHandler200([STORE_VALUE_BLOCK]),
    getGetV1ListUserGraphsMockHandler200([]),
  );
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <QueryClientProvider client={queryClient}>
      <NuqsTestingAdapter
        searchParams={`?flowID=${GRAPH_ID}&flowVersion=1`}
        hasMemory
        resetUrlUpdateQueueOnMount={false}
      >
        <OnboardingProvider>
          <TooltipProvider>
            <BuilderPage />
            <PlanStateProbe />
          </TooltipProvider>
        </OnboardingProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );
}

// The wait for the workflow's requests gets room for a slow CI runner
const LOAD_WAIT = { timeout: 10_000 };

function button(name: string) {
  return screen.getByRole("button", { name }) as HTMLButtonElement;
}

test("once the plan ended, the builder says so, and Run, Simulate and Schedule are off", async () => {
  openWorkflowInAcme({ state: "ended" });

  const notice = await screen.findByTestId(
    "builder-plan-notice",
    undefined,
    LOAD_WAIT,
  );

  expect(notice.textContent).toBe(`${READ_ONLY_REASON} Ask Dana to renew.`);
  expect(button("Run workflow").disabled).toBe(true);
  expect(button("Simulate workflow").disabled).toBe(true);
  expect(button("Schedule Workflow").disabled).toBe(true);
});

test("a run already going when the plan ends can still be stopped", async () => {
  openWorkflowInAcme({ state: "ended" });
  await screen.findByTestId("builder-plan-notice", undefined, LOAD_WAIT);

  act(() => useGraphStore.getState().setIsGraphRunning(true));

  const stop = await screen.findByRole("button", { name: "Stop workflow" });
  expect((stop as HTMLButtonElement).disabled).toBe(false);
});

test("before the end date a member's builder runs as usual, with no notice", async () => {
  openWorkflowInAcme({ state: "ending" });

  await waitFor(() => {
    expect(screen.getByTestId("plan-state").textContent).toBe("ending");
    expect(button("Run workflow").disabled).toBe(false);
  }, LOAD_WAIT);
  expect(screen.queryByTestId("builder-plan-notice")).toBeNull();
  expect(button("Simulate workflow").disabled).toBe(false);
  expect(button("Schedule Workflow").disabled).toBe(false);
});

// The banner's notice, as the banner gives it to each reader (its helpers'
// own tests cover the words): the warning to those who can renew, the grace
// days to everyone, then the reason, with Renew for those who can renew.
const GRACE_UNTIL = new Date("2027-01-23T00:00:00Z");
test.each([
  {
    state: "ending",
    can_renew: true,
    says: "Acme's plan ends on Jan 15. Contact us to renew.",
    link: "Contact us",
    runs: true,
  },
  {
    state: "grace",
    can_renew: true,
    says: "The plan ended on Jan 15. Full access until Jan 22. Renew",
    link: "Renew",
    runs: true,
  },
  {
    state: "grace",
    can_renew: false,
    says: "The plan ended on Jan 15. Full access until Jan 22.",
    link: null,
    runs: true,
  },
  {
    state: "ended",
    can_renew: true,
    says: `${READ_ONLY_REASON} Renew`,
    link: "Renew",
    runs: false,
  },
] as const)(
  "the builder shows the banner's notice: $state, can renew: $can_renew",
  async ({ state, can_renew, says, link, runs }) => {
    openWorkflowInAcme({ state, can_renew, full_access_until: GRACE_UNTIL });

    const notice = await screen.findByTestId(
      "builder-plan-notice",
      undefined,
      LOAD_WAIT,
    );

    expect(notice.textContent).toBe(says);
    const links = within(notice).queryAllByRole("link");
    expect(links.map((each) => each.textContent)).toEqual(link ? [link] : []);
    if (link) expect(links[0].getAttribute("href")).toBe(RENEW_PLAN_URL);
    expect(button("Run workflow").disabled).toBe(!runs);
    expect(button("Schedule Workflow").disabled).toBe(!runs);
  },
);

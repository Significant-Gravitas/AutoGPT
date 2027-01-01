import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import {
  getGetV1GetSpecificGraphMockHandler200,
  getGetV1GetSpecificGraphResponseMock200,
  getGetV1ListUserGraphsMockHandler200,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { getV2GetOrganizationPlan } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getGetV2GetOrganizationPlanMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { RENEW_PLAN_URL } from "@/services/org-team/plan-status";
import {
  PlanStateProbe,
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
  within,
} from "@testing-library/react";
import { http, HttpResponse, type RequestHandler } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { serveChatConnections } from "../../components/PlanLine/__tests__/serve-plan";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import BuilderPage from "../page";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useHistoryStore } from "../stores/historyStore";
import { useNodeStore } from "../stores/nodeStore";

// Once the plan of a workflow's organization has stopped, the builder still
// opens it, says why in one line, and turns off what the server refuses.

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

// IndexedDB does not exist in happy-dom; `browser.draft` is what it holds.
const browser = vi.hoisted(() => ({ draft: undefined as unknown }));
vi.mock("@/lib/dexie/db", () => ({
  DRAFT_EXPIRY_MS: 24 * 60 * 60 * 1000,
  db: {
    drafts: {
      put: async () => undefined,
      get: async () => browser.draft,
      delete: async () => {
        browser.draft = undefined;
      },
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
    properties: {
      input: { title: "Input", type: "string" },
      attachment: { title: "Attachment", type: "string", format: "file" },
    },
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
  trigger_setup_info: null,
});

beforeEach(() => {
  setTabIntroSeen("build", USER_ID);
});

afterEach(() => {
  browser.draft = undefined;
  useNodeStore.getState().setNodes([]);
  useNodeStore.getState().setNodeCounter(0);
  useEdgeStore.getState().setEdges([]);
  useGraphStore.getState().reset();
  useHistoryStore.getState().clear();
  vi.useRealTimers();
});

// Acme, whose plan is where `status` says, is the open organization, so the
// builder works in it. The person can't renew it unless `status` says so.
function openWorkflowInAcme(
  status: Partial<OrgPlanStatus>,
  answer?: () => RequestHandler,
  // A workflow that was never saved has no address of its own.
  searchParams = `?flowID=${GRAPH_ID}&flowVersion=1`,
) {
  workInAcme(planStatus(status));
  serveChatConnections(false);
  server.use(
    ...(answer ? [answer()] : []),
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
        searchParams={searchParams}
        hasMemory
        resetUrlUpdateQueueOnMount={false}
      >
        <OnboardingProvider>
          <TooltipProvider>
            <BuilderPage />
            <PlanStateProbe />
            <Toaster />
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

const REFUSED = [
  "Save",
  "Run workflow",
  "Simulate workflow",
  "Schedule Workflow",
  "Publish to Marketplace",
];

test("once the plan ended, the builder says so, and what the server refuses is off", async () => {
  openWorkflowInAcme({ state: "ended" });

  const notice = await screen.findByTestId(
    "builder-plan-notice",
    undefined,
    LOAD_WAIT,
  );

  await waitFor(() =>
    expect(notice.textContent).toBe(
      "Acme's plan ended on Jan 15. It's read-only for now, and everything is saved. Ask Dana to renew",
    ),
  );
  for (const name of REFUSED) expect(button(name).disabled).toBe(true);
  const upload = await screen.findByText(
    "Upload Attachment",
    undefined,
    LOAD_WAIT,
  );
  expect(upload.closest("button")?.disabled).toBe(true);

  // The reason stands where the button's name would, for a pointer and a key.
  act(() => button("Schedule Workflow").parentElement?.focus());
  expect((await screen.findByRole("tooltip")).textContent).toBe(
    "Read-only until Acme's plan is renewed",
  );
});

const SAVED =
  "Acme's plan ended on Jan 15. It's read-only for now, and everything is saved. Ask Dana to renew";
const UNSAVED =
  "Acme's plan ended on Jan 15, so your changes can't be saved. They stay in this browser for up to a day. Ask Dana to renew";

function setFirstBlockInput(input: string) {
  // As a person's first click, after which every change is theirs.
  fireEvent.pointerDown(document.body);
  act(() => {
    useNodeStore
      .getState()
      .updateNodeData(useNodeStore.getState().nodes[0].id, {
        hardcodedValues: { input },
      });
  });
}

test("while the canvas has changes that aren't saved, the line says how long they stay", async () => {
  openWorkflowInAcme({ state: "ended" });
  const notice = await screen.findByTestId(
    "builder-plan-notice",
    undefined,
    LOAD_WAIT,
  );
  await waitFor(() => expect(notice.textContent).toBe(SAVED));
  await waitFor(() =>
    expect(useGraphStore.getState().savedCanvas).not.toBeNull(),
  );

  setFirstBlockInput("changed");
  await waitFor(() => expect(notice.textContent).toBe(UNSAVED));

  setFirstBlockInput("hello");
  await waitFor(() => expect(notice.textContent).toBe(SAVED));
});

const LISTENS = /Your workflow will listen for its trigger/;
const startsFromTrigger = () =>
  getGetV2GetSpecificBlocksMockHandler200([
    { ...STORE_VALUE_BLOCK, uiType: "Webhook" },
  ]);

test("a workflow that starts from a trigger, which has no toolbar, has the line too", async () => {
  openWorkflowInAcme({ state: "ended" }, startsFromTrigger);

  await screen.findByText(
    "You are building a Trigger Workflow",
    undefined,
    LOAD_WAIT,
  );
  const notice = await screen.findByTestId("builder-plan-notice");
  await waitFor(() => expect(notice.textContent).toBe(SAVED));
  await waitFor(() =>
    expect(useGraphStore.getState().savedCanvas).not.toBeNull(),
  );

  // It doesn't run on its trigger now, so the banner doesn't say that it will.
  expect(screen.queryByText(LISTENS)).toBeNull();
  expect(screen.getByRole("link", { name: "Workflow Library" })).toBeDefined();

  setFirstBlockInput("changed");
  await waitFor(() => expect(notice.textContent).toBe(UNSAVED));
});

test("in the grace days it says until when everything works", async () => {
  openWorkflowInAcme(
    { state: "grace", full_access_until: new Date("2027-01-23T00:00:00Z") },
    startsFromTrigger,
  );

  expect(
    await screen.findByText(
      /^The plan ended on Jan 15\. Full access until Jan 22\./,
      undefined,
      LOAD_WAIT,
    ),
  ).toBeDefined();
  expect(screen.getByText(LISTENS)).toBeDefined();
});

const DRAFT = {
  id: GRAPH_ID,
  ownerId: USER_ID,
  nodes: [],
  edges: [],
  graphSchemas: { input: null, credentials: null, output: null },
  nodeCounter: 0,
  flowVersion: 1,
};

async function openWithDraft() {
  openWorkflowInAcme({ state: "ended" });
  browser.draft = { ...DRAFT, savedAt: Date.now() - 60_000 };
  await screen.findByText("Unsaved changes found", undefined, LOAD_WAIT);
  const notice = await screen.findByTestId("builder-plan-notice");
  await waitFor(() => expect(notice.textContent).toBe(UNSAVED));
  return notice;
}

async function untilDraftBoxIsGone() {
  await waitFor(() =>
    expect(screen.queryByText("Unsaved changes found")).toBeNull(),
  );
}

test("says so beside the box that found a draft, until it is discarded", async () => {
  const notice = await openWithDraft();

  fireEvent.click(screen.getByRole("button", { name: "Discard changes" }));
  await untilDraftBoxIsGone();
  await waitFor(() => expect(notice.textContent).toBe(SAVED));
});

test("still says so once that box was closed without an answer", async () => {
  const notice = await openWithDraft();

  fireEvent.keyDown(document, { key: "Escape" });
  await untilDraftBoxIsGone();
  expect(notice.textContent).toBe(UNSAVED);
});

test("a workflow that was never saved stays in this tab, once it has a block", async () => {
  openWorkflowInAcme({ state: "ended" }, undefined, "");
  const notice = await screen.findByTestId(
    "builder-plan-notice",
    undefined,
    LOAD_WAIT,
  );
  await waitFor(() => expect(notice.textContent).toBe(SAVED));

  act(() => {
    useNodeStore
      .getState()
      .addBlock(STORE_VALUE_BLOCK, { input: "hello" }, { x: 0, y: 0 });
  });
  await waitFor(() =>
    expect(notice.textContent).toBe(
      "Acme's plan ended on Jan 15, so this workflow can't be saved. It stays in this tab for up to a day. Ask Dana to renew",
    ),
  );
});

test("the chat with the builder, which the server wouldn't open, is off", async () => {
  let opened = 0;
  openWorkflowInAcme({ state: "ended" }, () =>
    http.post("*/api/chat/sessions", () => {
      opened += 1;
      return HttpResponse.json({ detail: "refused" }, { status: 402 });
    }),
  );
  await screen.findByTestId("builder-plan-notice", undefined, LOAD_WAIT);

  const chat = button("Chat with builder");
  expect(chat.disabled).toBe(true);
  fireEvent.click(chat);
  expect(screen.queryByRole("complementary")).toBeNull();
  expect(opened).toBe(0);

  act(() => chat.parentElement?.focus());
  expect((await screen.findByRole("tooltip")).textContent).toBe(
    "Read-only until Acme's plan is renewed",
  );
});

test.each([
  ["none", "Acme has no plan yet. Chats and workflows start when it has one."],
  [
    "canceled",
    "Acme's plan was canceled. Chats and workflows start again with a new plan.",
  ],
] as const)("says the same of a plan that is %s", async (state, sentence) => {
  openWorkflowInAcme({ state: "none" }, () =>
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

  const notice = await screen.findByTestId(
    "builder-plan-notice",
    undefined,
    LOAD_WAIT,
  );
  await waitFor(() => expect(notice.textContent).toBe(`${sentence} Ask Dana`));
  for (const name of REFUSED) expect(button(name).disabled).toBe(true);
});

test.each([
  ["ending", 1],
  ["ended", 0],
] as const)(
  "with a plan that is %s, the save shortcut sends %s saves",
  async (state, saves) => {
    let sent = 0;
    openWorkflowInAcme({ state }, () =>
      http.put("*/api/graphs/:graphId", () => {
        sent += 1;
        return HttpResponse.json({
          graph: { ...SAVED_WORKFLOW, version: 2 },
          skipped_webhook_presets: [],
        });
      }),
    );
    await waitFor(() => {
      expect(screen.getByTestId("plan-state").textContent).toBe(state);
      expect(button("Save").disabled).toBe(state === "ended");
      expect(useNodeStore.getState().nodes).toHaveLength(1);
    }, LOAD_WAIT);
    act(() => {
      useNodeStore
        .getState()
        .updateNodeData(useNodeStore.getState().nodes[0].id, {
          hardcodedValues: { input: "changed" },
        });
    });

    fireEvent.keyDown(window, { key: "s", ctrlKey: true });
    if (saves > 0) {
      expect(
        await screen.findByText("Workflow saved successfully"),
      ).toBeDefined();
      expect(sent).toBe(saves);
    } else {
      // Sent after the shortcut and through the same client, so a save would
      // have landed by then.
      await act(async () => {
        await getV2GetOrganizationPlan("org-acme");
        await getV2GetOrganizationPlan("org-acme");
      });
      expect(sent).toBe(0);
    }
  },
);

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
// days to everyone.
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

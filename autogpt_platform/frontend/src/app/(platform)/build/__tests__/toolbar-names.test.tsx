import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import {
  getGetV1GetExecutionDetailsMockHandler200,
  getGetV1GetSpecificGraphMockHandler200,
  getGetV1GetSpecificGraphResponseMock200,
  getGetV1ListUserGraphsMockHandler200,
  getPostV1ExecuteGraphAgentMockHandler200,
  getPostV1ExecuteGraphAgentResponseMock200,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import type { GraphExecutionWithNodes } from "@/app/api/__generated__/models/graphExecutionWithNodes";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import BuilderPage from "../page";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useHistoryStore } from "../stores/historyStore";
import { useNodeStore } from "../stores/nodeStore";

// The builder's icon-only buttons are named after what they do, as their
// tooltips say, so a screen reader says more than "button" (#17608).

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

const AGENT_OUTPUT_BLOCK: BlockInfo = {
  id: "363ae599-353e-4804-937e-b2ee3cef3da4",
  name: "Agent Output",
  description: "Shows a value as the workflow's output.",
  inputSchema: {
    type: "object",
    properties: {
      value: { title: "Value" },
      name: { title: "Name", type: "string" },
    },
  },
  outputSchema: { type: "object", properties: { output: { title: "Output" } } },
  costs: [],
  categories: [],
  contributors: [],
  staticOutput: false,
  uiType: "Output",
};

const SAVED_WORKFLOW = getGetV1GetSpecificGraphResponseMock200({
  id: GRAPH_ID,
  version: 1,
  is_active: true,
  name: "Saved workflow",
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
    {
      id: "1c21c084-35a8-4f0e-8b6f-2d9c7e4a1b22",
      block_id: AGENT_OUTPUT_BLOCK.id,
      input_default: { name: "result" },
      metadata: { position: { x: 400, y: 0 } },
      graph_id: GRAPH_ID,
      graph_version: 1,
      input_links: [],
      output_links: [],
    },
  ],
  links: [],
  sub_graphs: [],
  input_schema: { type: "object", properties: {} },
  // An output, so Outputs is enabled once the workflow has loaded
  output_schema: {
    type: "object",
    properties: { result: { title: "result" } },
  },
  credentials_input_schema: { type: "object", properties: {} },
  has_external_trigger: false,
  has_human_in_the_loop: false,
  has_sensitive_action: false,
  trigger_setup_info: null,
});

// What the builder reads back once a run has started
const QUEUED_RUN: GraphExecutionWithNodes = {
  id: "execution-1",
  user_id: USER_ID,
  graph_id: GRAPH_ID,
  graph_version: 1,
  inputs: {},
  credential_inputs: null,
  nodes_input_masks: null,
  preset_id: null,
  status: "QUEUED",
  stats: null,
  outputs: {},
  node_executions: [],
};

beforeEach(() => {
  setTabIntroSeen("build", USER_ID);
  server.use(
    getGetV1GetSpecificGraphMockHandler200(SAVED_WORKFLOW),
    getGetV2GetSpecificBlocksMockHandler200([
      STORE_VALUE_BLOCK,
      AGENT_OUTPUT_BLOCK,
    ]),
    getGetV1ListUserGraphsMockHandler200([]),
  );
});

afterEach(() => {
  useNodeStore.getState().setNodes([]);
  useNodeStore.getState().setNodeCounter(0);
  useEdgeStore.getState().setEdges([]);
  useGraphStore.getState().reset();
  useHistoryStore.getState().clear();
});

function renderSavedWorkflow() {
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
          </TooltipProvider>
        </OnboardingProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );
}

// The wait for the workflow's requests gets room for a slow CI runner
const LOAD_WAIT = { timeout: 10_000 };

// Run is enabled as soon as the URL names a workflow; Outputs only once the
// workflow, which has an output, has loaded. One wait covers both.
function findRunButtonOnceLoaded() {
  return waitFor(() => {
    const outputs = screen.getByRole("button", { name: "Workflow Outputs" });
    expect(outputs).toHaveProperty("disabled", false);
    const run = screen.getByRole("button", { name: "Run workflow" });
    expect(run).toHaveProperty("disabled", false);
    return run;
  }, LOAD_WAIT);
}

// Each toolbar button's name, and its tooltip
const TOOLBAR = [
  ["Workflow Outputs", "Workflow Outputs"],
  [
    "Simulate workflow",
    "Simulate workflow (no real execution — LLM-generated outputs)",
  ],
  ["Run workflow", "Run workflow"],
  ["Schedule Workflow", "Schedule Workflow"],
  ["Publish to Marketplace", "Publish to Marketplace"],
] as const;

test("each button in the builder's toolbar is named as its tooltip names it", async () => {
  renderSavedWorkflow();
  await findRunButtonOnceLoaded();

  for (const [name] of TOOLBAR) {
    expect(screen.getByRole("button", { name })).toBeDefined();
  }
});

// The Button atom shows its aria-label as a tooltip on icon-only buttons;
// these sit inside a Tooltip of their own, so it must not add a second one
test("focusing each toolbar button opens one tooltip, its own", async () => {
  renderSavedWorkflow();
  await findRunButtonOnceLoaded();

  for (const [name, tooltip] of TOOLBAR) {
    const button = screen.getByRole("button", { name });
    act(() => button.focus());
    const open = await screen.findAllByRole("tooltip");
    expect(open.map((element) => element.textContent)).toEqual([tooltip]);

    act(() => button.blur());
    await waitFor(() => expect(screen.queryAllByRole("tooltip")).toEqual([]));
  }
});

test("the Run button is named Stop workflow while the workflow runs, as its tooltip is", async () => {
  renderSavedWorkflow();
  await findRunButtonOnceLoaded();

  act(() => useGraphStore.getState().setIsGraphRunning(true));

  const stop = await screen.findByRole("button", { name: "Stop workflow" });
  expect(screen.queryByRole("button", { name: "Run workflow" })).toBeNull();
  act(() => stop.focus());
  expect((await screen.findByRole("tooltip")).textContent).toBe(
    "Stop workflow",
  );
});

test("the Run button is named Processing... while its run is being started", async () => {
  let releaseRun = () => {};
  const runHeld = new Promise<void>((resolve) => {
    releaseRun = resolve;
  });
  server.use(
    getPostV1ExecuteGraphAgentMockHandler200(async () => {
      await runHeld;
      return getPostV1ExecuteGraphAgentResponseMock200({
        id: QUEUED_RUN.id,
        user_id: USER_ID,
        graph_id: GRAPH_ID,
        graph_version: 1,
        status: "QUEUED",
      });
    }),
    getGetV1GetExecutionDetailsMockHandler200(QUEUED_RUN),
  );
  const user = userEvent.setup();
  renderSavedWorkflow();
  const run = await findRunButtonOnceLoaded();

  try {
    await user.click(run);

    const processing = await screen.findByRole("button", {
      name: "Processing...",
    });
    expect(processing).toHaveProperty("disabled", true);
  } finally {
    releaseRun();
  }
  // Started, so the run request has been answered before the test ends
  expect(
    await screen.findByRole("button", { name: "Stop workflow" }),
  ).toBeDefined();
});

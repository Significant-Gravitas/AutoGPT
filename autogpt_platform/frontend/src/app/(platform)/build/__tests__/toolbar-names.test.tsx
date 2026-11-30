import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import {
  getGetV1GetSpecificGraphMockHandler200,
  getGetV1GetSpecificGraphResponseMock200,
  getGetV1ListUserGraphsMockHandler200,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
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
  output_schema: { type: "object", properties: {} },
  credentials_input_schema: { type: "object", properties: {} },
  has_external_trigger: false,
  has_human_in_the_loop: false,
  has_sensitive_action: false,
  trigger_setup_info: null,
});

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

// Waits that span the workflow's requests get room for a slow CI runner
const LOAD_WAIT = { timeout: 10_000 };

// Once the workflow has loaded, Run is enabled
async function findRunButton() {
  const run = await screen.findByRole(
    "button",
    { name: "Run workflow" },
    LOAD_WAIT,
  );
  await waitFor(() => expect(run).toHaveProperty("disabled", false), LOAD_WAIT);
  return run;
}

test("each button in the builder's toolbar is named as its tooltip names it", async () => {
  renderSavedWorkflow();
  await findRunButton();

  for (const name of [
    "Workflow Outputs",
    "Simulate workflow",
    "Run workflow",
    "Schedule Workflow",
    "Publish to Marketplace",
  ]) {
    expect(screen.getByRole("button", { name })).toBeDefined();
  }
});

test("the Run button is named Stop workflow while the workflow runs, as its tooltip is", async () => {
  renderSavedWorkflow();
  await findRunButton();

  act(() => useGraphStore.getState().setIsGraphRunning(true));

  const stop = await screen.findByRole("button", { name: "Stop workflow" });
  expect(screen.queryByRole("button", { name: "Run workflow" })).toBeNull();
  act(() => stop.focus());
  expect((await screen.findByRole("tooltip")).textContent).toBe(
    "Stop workflow",
  );
});

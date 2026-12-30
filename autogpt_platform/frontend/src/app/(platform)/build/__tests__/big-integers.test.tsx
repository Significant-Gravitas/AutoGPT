import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV1ListUserGraphsMockHandler200 } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import BuilderPage from "../page";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useHistoryStore } from "../stores/historyStore";
import { useNodeStore } from "../stores/nodeStore";

const USER_ID = "user-1";
const GRAPH_ID = "graph-1";
const NODE_ID = "c019852e-7d1c-4d6e-9a43-0f3b8a2e5d11";
const EXECUTION_ID = "execution-1";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "builder@example.com" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));

// The websocket only reports run progress, which these tests don't follow;
// a stand-in keeps the real client from opening one.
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

// IndexedDB does not exist in happy-dom; drafts live in memory instead.
const drafts = vi.hoisted(() => new Map<string, { id: string }>());
vi.mock("@/lib/dexie/db", () => ({
  DRAFT_EXPIRY_MS: 24 * 60 * 60 * 1000,
  db: {
    drafts: {
      put: async (draft: { id: string }) => {
        drafts.set(draft.id, draft);
      },
      get: async (id: string) => drafts.get(id),
      delete: async (id: string) => {
        drafts.delete(id);
      },
    },
  },
  cleanupExpiredDrafts: async () => 0,
  deleteDraftIf: async (
    id: string,
    condition: (draft: { id: string }) => boolean,
  ) => {
    const draft = drafts.get(id);
    return draft && condition(draft) && drafts.delete(id) ? 1 : 0;
  },
}));

// The Agent Number Input block, as backend/blocks/io.py describes it.
const NUMBER_INPUT_BLOCK: BlockInfo = {
  id: "96dae2bb-97a2-41c2-bd2f-13a3b5a8ea98",
  name: "Agent Number Input",
  description: "Block for number input.",
  inputSchema: {
    type: "object",
    properties: {
      name: {
        title: "Name",
        type: "string",
        description: "The name of the input.",
      },
      value: {
        title: "Default Value",
        anyOf: [{ type: "integer" }, { type: "null" }],
        description: "Number input.",
        default: null,
        advanced: false,
      },
    },
    required: ["name"],
  },
  outputSchema: {
    type: "object",
    properties: { result: { title: "Result", type: "integer" } },
  },
  costs: [],
  categories: [],
  contributors: [],
  staticOutput: true,
  uiType: "Input",
};

// Waits that span requests and renders get room for a slow CI runner.
const NETWORK_WAIT = { timeout: 10_000 };

// A saved workflow whose Number Input holds `value`, written as the backend
// writes it: an integer is a bare JSON number with every digit. A JavaScript
// object can't carry it: a literal would already be rounded.
function savedGraphText(version: number, name: string, value: string) {
  return JSON.stringify({
    id: GRAPH_ID,
    version,
    is_active: true,
    name,
    description: "",
    user_id: USER_ID,
    nodes: [
      {
        id: NODE_ID,
        block_id: NUMBER_INPUT_BLOCK.id,
        input_default: { name: "order_id", value: "@value" },
        metadata: { position: { x: 0, y: 0 } },
        input_links: [],
        output_links: [],
        graph_id: GRAPH_ID,
        graph_version: version,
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
  }).replace('"@value"', value);
}

// A finished run in which the Number Input passed `value` on, written as the
// backend writes it.
function runText(value: string) {
  return JSON.stringify({
    id: EXECUTION_ID,
    user_id: USER_ID,
    graph_id: GRAPH_ID,
    graph_version: 1,
    inputs: {},
    credential_inputs: null,
    nodes_input_masks: null,
    preset_id: null,
    status: "COMPLETED",
    stats: null,
    outputs: {},
    node_executions: [
      {
        user_id: USER_ID,
        graph_id: GRAPH_ID,
        graph_version: 1,
        graph_exec_id: EXECUTION_ID,
        node_exec_id: "node-execution-1",
        node_id: NODE_ID,
        block_id: NUMBER_INPUT_BLOCK.id,
        status: "COMPLETED",
        input_data: { name: "order_id", value: "@value" },
        output_data: { result: ["@value"] },
        add_time: "2026-11-30T09:00:00Z",
        queue_time: "2026-11-30T09:00:00Z",
        start_time: "2026-11-30T09:00:01Z",
        end_time: "2026-11-30T09:00:02Z",
      },
    ],
  }).replaceAll('"@value"', value);
}

let saves: string[];

beforeEach(() => {
  drafts.clear();
  saves = [];
  setTabIntroSeen("build", USER_ID);
  // The builder saves into a loaded organization.
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    isLoaded: true,
  });
});

afterEach(() => {
  useNodeStore.getState().setNodes([]);
  useNodeStore.getState().setNodeCounter(0);
  useEdgeStore.getState().setEdges([]);
  useGraphStore.getState().reset();
  useHistoryStore.getState().clear();
});

function mockBackend(storedValue: string) {
  server.use(
    http.get(
      "/api/proxy/api/graphs/:graphId",
      () =>
        new HttpResponse(savedGraphText(1, "Order lookup", storedValue), {
          headers: { "Content-Type": "application/json" },
        }),
    ),
    http.get(
      "/api/proxy/api/graphs/:graphId/executions/:graphExecId",
      () =>
        new HttpResponse(runText(storedValue), {
          headers: { "Content-Type": "application/json" },
        }),
    ),
    // Answers a save with the workflow as version 2, keeping the request's
    // text as it arrived, every digit of it.
    http.put("/api/proxy/api/graphs/:graphId", async ({ request }) => {
      const body = await request.text();
      saves.push(body);
      const { name } = JSON.parse(body) as { name: string };
      return new HttpResponse(
        `{"graph":${savedGraphText(2, name, storedValue)},"skipped_webhook_presets":[]}`,
        { headers: { "Content-Type": "application/json" } },
      );
    }),
    getGetV2GetSpecificBlocksMockHandler200([NUMBER_INPUT_BLOCK]),
    getGetV1ListUserGraphsMockHandler200([]),
  );
}

function renderBuilder(searchParams = `flowID=${GRAPH_ID}&flowVersion=1`) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <QueryClientProvider client={queryClient}>
      <NuqsTestingAdapter searchParams={searchParams} hasMemory>
        <OnboardingProvider>
          <TooltipProvider>
            <BuilderPage />
            <Toaster />
          </TooltipProvider>
        </OnboardingProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );
}

// The value a save sent for the Number Input, read from the request's own
// text: a digit string survives JSON.parse, a rounded number does not match.
function savedValue(body: string) {
  const graph = JSON.parse(body) as {
    nodes: { input_default: { value?: unknown } }[];
  };
  return graph.nodes[0].input_default.value;
}

test.each([
  ["just past 2^53", "9007199254740993"],
  ["int64 max", "9223372036854775807"],
  ["negative", "-9007199254740993"],
])(
  "a stored integer %s shows every digit, and saving after only a rename sends it unchanged",
  async (_case, storedValue) => {
    const user = userEvent.setup();
    mockBackend(storedValue);
    renderBuilder();

    // React Flow hides a node until it has measured it, which happy-dom never
    // does, so the field is only in the hidden part of the tree.
    const field = await screen.findByRole<HTMLInputElement>(
      "spinbutton",
      { hidden: true },
      NETWORK_WAIT,
    );
    expect(field.value, "the Number Input should show the stored value").toBe(
      storedValue,
    );

    await user.click(screen.getByTestId("save-control-save-button"));
    const name = await screen.findByTestId("save-control-name-input");
    await waitFor(() => expect(name).toHaveProperty("value", "Order lookup"));
    await user.clear(name);
    await user.type(name, "Order lookup renamed");
    await user.click(
      await screen.findByRole("button", { name: "Save Workflow" }),
    );

    await waitFor(() => expect(saves).toHaveLength(1), NETWORK_WAIT);
    expect(savedValue(saves[0])).toBe(storedValue);
    expect(JSON.parse(saves[0]).name).toBe("Order lookup renamed");
  },
);

test("a run's step output shows every digit of an integer beyond 2^53", async () => {
  mockBackend("9007199254740993");
  renderBuilder(
    `flowID=${GRAPH_ID}&flowVersion=1&flowExecutionID=${EXECUTION_ID}`,
  );

  const output = await waitFor(() => {
    const panel = document.querySelector<HTMLElement>(
      '[data-tutorial-id="node-output"]',
    );
    expect(panel, "the step should show its output").not.toBeNull();
    return panel!;
  }, NETWORK_WAIT);
  expect(await within(output).findByText("9007199254740993")).toBeDefined();
});

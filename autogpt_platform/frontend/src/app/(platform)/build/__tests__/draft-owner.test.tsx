import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV1ListUserGraphsMockHandler200 } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import BuilderPage from "../page";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useHistoryStore } from "../stores/historyStore";
import { useNodeStore } from "../stores/nodeStore";

const auth = vi.hoisted(() => ({ userId: "user-1" }));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: auth.userId, email: `${auth.userId}@example.com` },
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

// The id of the unsaved workflow this tab was building
const TEMP_FLOW_ID = "temp_unsaved-workflow";

// What the last account left autosaved for that unsaved workflow
function unsavedWorkflowDraft(ownerId?: string) {
  return {
    id: TEMP_FLOW_ID,
    ownerId,
    nodes: [
      {
        id: "1",
        type: "custom",
        position: { x: 0, y: 0 },
        data: {
          title: "Store Value",
          block_id: STORE_VALUE_BLOCK.id,
          description: STORE_VALUE_BLOCK.description,
          inputSchema: STORE_VALUE_BLOCK.inputSchema,
          outputSchema: STORE_VALUE_BLOCK.outputSchema,
          categories: [],
          costs: [],
          uiType: "Standard",
          hardcodedValues: { input: "a private api key" },
          metadata: {},
        },
      },
    ],
    edges: [],
    graphSchemas: { input: null, credentials: null, output: null },
    nodeCounter: 1,
    savedAt: Date.now(),
  };
}

beforeEach(() => {
  drafts.clear();
  window.sessionStorage.setItem("builder_temp_flow_id", TEMP_FLOW_ID);
  setTabIntroSeen("build", auth.userId);
  server.use(
    getGetV2GetSpecificBlocksMockHandler200([STORE_VALUE_BLOCK]),
    getGetV1ListUserGraphsMockHandler200([]),
  );
});

afterEach(() => {
  window.sessionStorage.clear();
  auth.userId = "user-1";
  useNodeStore.getState().setNodes([]);
  useNodeStore.getState().setNodeCounter(0);
  useEdgeStore.getState().setEdges([]);
  useGraphStore.getState().reset();
  useHistoryStore.getState().clear();
});

function renderNewWorkflow() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const tree = () => (
    <QueryClientProvider client={queryClient}>
      <NuqsTestingAdapter hasMemory resetUrlUpdateQueueOnMount={false}>
        <OnboardingProvider>
          <TooltipProvider>
            <BuilderPage />
          </TooltipProvider>
        </OnboardingProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>
  );
  const view = render(tree());
  return () => view.rerender(tree());
}

// The builder checks for a draft once a new workflow has loaded
const CHECK_WAIT = { timeout: 10_000 };

test("offers the account that left an unsaved workflow to restore it", async () => {
  drafts.set(TEMP_FLOW_ID, unsavedWorkflowDraft("user-1"));

  renderNewWorkflow();

  expect(
    await screen.findByText("Restore changes", {}, CHECK_WAIT),
  ).toBeDefined();
});

test("does not offer another account's unsaved workflow to the next account signing in on this tab", async () => {
  drafts.set(TEMP_FLOW_ID, unsavedWorkflowDraft("user-1"));
  auth.userId = "user-2";

  renderNewWorkflow();

  await waitFor(() => expect(drafts.has(TEMP_FLOW_ID)).toBe(false), CHECK_WAIT);
  expect(screen.queryByText("Restore changes")).toBeNull();
});

test("does not offer an unsaved workflow saved without an owner", async () => {
  drafts.set(TEMP_FLOW_ID, unsavedWorkflowDraft());

  renderNewWorkflow();

  await waitFor(() => expect(drafts.has(TEMP_FLOW_ID)).toBe(false), CHECK_WAIT);
  expect(screen.queryByText("Restore changes")).toBeNull();
});

test("resets the canvas and checks recovery again when the account changes in place", async () => {
  drafts.set(TEMP_FLOW_ID, unsavedWorkflowDraft("user-1"));
  const rerender = renderNewWorkflow();
  const restore = await screen.findByRole(
    "button",
    { name: "Restore changes" },
    CHECK_WAIT,
  );
  restore.click();
  expect(await screen.findByText("Store Value", {}, CHECK_WAIT)).toBeDefined();

  auth.userId = "user-2";
  setTabIntroSeen("build", auth.userId);
  const nextDraft = unsavedWorkflowDraft("user-2");
  nextDraft.nodes[0].id = "2";
  drafts.set(TEMP_FLOW_ID, nextDraft);
  rerender();

  const nextRestore = await screen.findByRole(
    "button",
    { name: "Restore changes" },
    CHECK_WAIT,
  );
  expect(screen.queryByText("Store Value")).toBeNull();
  nextRestore.click();
  const restoredBlock = await screen.findByText("Store Value", {}, CHECK_WAIT);
  expect(restoredBlock.closest("[data-id]")?.getAttribute("data-id")).toBe(
    "custom-node-2",
  );
});

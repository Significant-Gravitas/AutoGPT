import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV1ListUserGraphsMockHandler200 } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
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
}));

// The Agent Output block as backend/blocks/io.py describes it: `value` is
// `Any`, so its schema names no type.
const AGENT_OUTPUT_BLOCK: BlockInfo = {
  id: "363ae599-353e-4804-937e-b2ee3cef3da4",
  name: "Agent Output",
  description: "Records the output of the workflow.",
  inputSchema: {
    type: "object",
    properties: {
      value: {
        title: "Value",
        description: "The value to be recorded as output.",
        default: null,
        advanced: false,
      },
      name: {
        title: "Name",
        type: "string",
        description: "The name of the output.",
      },
    },
    required: ["name"],
  },
  outputSchema: {
    type: "object",
    properties: { output: { title: "Output" }, name: { title: "Name" } },
  },
  costs: [],
  categories: [],
  contributors: [],
  staticOutput: false,
  uiType: "Output",
};

// Waits that span requests and renders get room for a slow CI runner.
const NETWORK_WAIT = { timeout: 10_000 };

// A saved workflow whose Agent Output holds `value`, as a workflow imported or
// written through the API can.
function savedGraph(version: number, name: string, value: unknown) {
  return {
    id: GRAPH_ID,
    version,
    is_active: true,
    name,
    description: "",
    user_id: USER_ID,
    nodes: [
      {
        id: NODE_ID,
        block_id: AGENT_OUTPUT_BLOCK.id,
        input_default: { name: "result", value },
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
    has_sensitive_action: false,
    trigger_setup_info: null,
  };
}

let versions: Map<number, ReturnType<typeof savedGraph>>;
let saves: string[];

beforeEach(() => {
  drafts.clear();
  saves = [];
  setTabIntroSeen("build", USER_ID);
});

afterEach(resetBuilderStores);

function resetBuilderStores() {
  useNodeStore.getState().setNodes([]);
  useNodeStore.getState().setNodeCounter(0);
  useEdgeStore.getState().setEdges([]);
  useGraphStore.getState().reset();
  useHistoryStore.getState().clear();
}

// Serves the workflow as saved, and keeps each save as the next version, so
// opening that version reads back exactly what the builder sent.
function mockBackend(storedValue: unknown) {
  versions = new Map([[1, savedGraph(1, "Results", storedValue)]]);
  server.use(
    http.get("/api/proxy/api/graphs/:graphId", ({ request }) => {
      const version = new URL(request.url).searchParams.get("version");
      return HttpResponse.json(versions.get(Number(version ?? 1)));
    }),
    http.put("/api/proxy/api/graphs/:graphId", async ({ request }) => {
      const body = await request.text();
      saves.push(body);
      const sent = JSON.parse(body) as {
        name: string;
        nodes: { input_default: { value?: unknown } }[];
      };
      const version = versions.size + 1;
      const graph = savedGraph(
        version,
        sent.name,
        sent.nodes[0].input_default.value,
      );
      versions.set(version, graph);
      return HttpResponse.json({ graph, skipped_webhook_presets: [] });
    }),
    getGetV2GetSpecificBlocksMockHandler200([AGENT_OUTPUT_BLOCK]),
    getGetV1ListUserGraphsMockHandler200([]),
  );
}

function renderBuilder(version: number) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <NuqsTestingAdapter
        searchParams={`flowID=${GRAPH_ID}&flowVersion=${version}`}
        hasMemory
      >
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

// React Flow hides a node until it has measured it, which happy-dom never
// does, so the step's fields are only in the hidden part of the tree, where
// they have no accessible name: find them by role without one, or by label.
async function findValueVariant() {
  return screen.findByLabelText("Value — variant", {}, NETWORK_WAIT);
}

function numberFields() {
  return screen
    .queryAllByRole<HTMLInputElement>("spinbutton", { hidden: true })
    .map((field) => field.value);
}

// The Value field's JSON boxes; the Name field is the one text box that
// isn't one.
function jsonFields() {
  return screen
    .queryAllByRole<HTMLTextAreaElement>("textbox", { hidden: true })
    .filter((field) => field.tagName === "TEXTAREA")
    .map((field) => JSON.parse(field.value) as unknown);
}

function shownText() {
  return Array.from(
    document.querySelectorAll<HTMLInputElement>("input, textarea"),
  ).map((field) => field.value);
}

async function saveRenamed(name: string) {
  const user = userEvent.setup();
  await user.click(screen.getByTestId("save-control-save-button"));
  const nameInput = await screen.findByTestId("save-control-name-input");
  await waitFor(() => expect(nameInput).toHaveProperty("value", "Results"));
  await user.clear(nameInput);
  await user.type(nameInput, name);
  await user.click(
    await screen.findByRole("button", { name: "Save Workflow" }),
  );
  await waitFor(() => expect(saves).toHaveLength(1), NETWORK_WAIT);
  return (JSON.parse(saves[0]) as { nodes: { input_default: unknown }[] })
    .nodes[0].input_default;
}

// Opens the saved version afresh, as a reload does, so the canvas shows only
// what the backend returned for it.
async function reopenSavedVersion(unmount: () => void) {
  unmount();
  resetBuilderStores();
  renderBuilder(2);
  expect((await findValueVariant()).textContent).toContain("array");
}

test("an Any input's stored list of numbers is shown as numbers and saved unchanged", async () => {
  const stored = [1, -2, 3.5];
  mockBackend(stored);
  const { unmount } = renderBuilder(1);

  expect((await findValueVariant()).textContent).toContain("array");
  expect(numberFields()).toEqual(["1", "-2", "3.5"]);
  expect(shownText()).not.toContain("1,-2,3.5");

  expect(await saveRenamed("Results renamed")).toEqual({
    name: "result",
    value: stored,
  });

  await reopenSavedVersion(unmount);
  await waitFor(() => expect(numberFields()).toEqual(["1", "-2", "3.5"]));
});

test("an Any input's stored list of objects is shown as JSON and saved unchanged", async () => {
  const stored = [
    { x: 3, y: [4] },
    { name: "b", tags: ["c"] },
  ];
  mockBackend(stored);
  const { unmount } = renderBuilder(1);

  expect((await findValueVariant()).textContent).toContain("array");
  expect(jsonFields()).toEqual(stored);
  expect(shownText().join("\n")).not.toContain("[object Object]");

  expect(await saveRenamed("Results renamed")).toEqual({
    name: "result",
    value: stored,
  });

  await reopenSavedVersion(unmount);
  await waitFor(() => expect(jsonFields()).toEqual(stored));
});

test("edited items of a stored list keep their types through a save and a reload", async () => {
  mockBackend([1, -2, { x: 3 }]);
  const { unmount } = renderBuilder(1);

  expect((await findValueVariant()).textContent).toContain("array");
  const second = screen.getAllByRole<HTMLInputElement>("spinbutton", {
    hidden: true,
  })[1];
  // Clearing a number to type another leaves it a number field.
  fireEvent.change(second, { target: { value: "" } });
  await waitFor(() => expect(numberFields()).toEqual(["1", ""]));
  fireEvent.change(second, { target: { value: "5" } });
  const json = screen
    .getAllByRole<HTMLTextAreaElement>("textbox", { hidden: true })
    .find((field) => field.tagName === "TEXTAREA")!;
  fireEvent.change(json, { target: { value: '{"x": 4, "z": [true]}' } });

  await waitFor(() => expect(numberFields()).toEqual(["1", "5"]));
  expect(await saveRenamed("Results renamed")).toEqual({
    name: "result",
    value: [1, 5, { x: 4, z: [true] }],
  });

  await reopenSavedVersion(unmount);
  await waitFor(() => {
    expect(numberFields()).toEqual(["1", "5"]);
    expect(jsonFields()).toEqual([{ x: 4, z: [true] }]);
  });
});

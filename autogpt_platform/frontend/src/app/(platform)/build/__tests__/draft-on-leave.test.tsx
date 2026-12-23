import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import {
  getGetV1GetSpecificGraphResponseMock200,
  getGetV1ListUserGraphsMockHandler200,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import type { BuilderDraft } from "@/lib/dexie/db";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { useState } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import BuilderPage from "../page";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useNodeStore } from "../stores/nodeStore";
import { useSaveGraph } from "../hooks/useSaveGraph";
import { convertNodesPlusBlockInfoIntoCustomNodes } from "../components/helper";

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

// IndexedDB does not exist in happy-dom; drafts live in memory instead.
const drafts = vi.hoisted(() => new Map<string, unknown>());
vi.mock("@/lib/dexie/db", () => ({
  DRAFT_EXPIRY_MS: 24 * 60 * 60 * 1000,
  db: {
    drafts: {
      put: async (draft: { id: string }) => {
        drafts.set(draft.id, structuredClone(draft));
      },
      get: async (id: string) => drafts.get(id),
      delete: async (id: string) => {
        drafts.delete(id);
      },
    },
  },
  cleanupExpiredDrafts: async () => 0,
}));

const BLOCK: BlockInfo = {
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
const WAIT = { timeout: 10_000 };
const versions = new Map<string, GraphModel[]>();

function workflow(id: string, version: number, input: string): GraphModel {
  const node = (nodeID: string, value: string, x: number) => ({
    id: nodeID,
    block_id: BLOCK.id,
    input_default: { input: value },
    metadata: { position: { x, y: 0 } },
    graph_id: id,
    graph_version: version,
    input_links: [],
    output_links: [],
  });
  return getGetV1GetSpecificGraphResponseMock200({
    id,
    version,
    is_active: true,
    name: id,
    user_id: "user-1",
    nodes: [node(`${id}-1`, input, 0), node(`${id}-2`, "second", 400)],
    links: [
      {
        id: `${id}-link`,
        source_id: `${id}-1`,
        sink_id: `${id}-2`,
        source_name: "output",
        sink_name: "input",
        is_static: true,
      },
    ],
    input_schema: {},
    output_schema: {},
    credentials_input_schema: {},
  } as unknown as Partial<GraphModel>);
}

const blockNodes = [
  convertNodesPlusBlockInfoIntoCustomNodes(
    workflow("new", 1, "").nodes![0],
    BLOCK,
  ),
];

function SaveButton() {
  const { saveGraph } = useSaveGraph({ showToast: false });
  return <button onClick={() => void saveGraph()}>Save it</button>;
}

/** The app around the builder: links to workflows, and one away from it. */
function App() {
  // The app draws its pages afresh for another organization.
  const organization = useOrgTeamStore((state) => state.activeOrgID);
  const [isBuilderOpen, setIsBuilderOpen] = useState(true);
  const [, setQuery] = useQueryStates({
    flowID: parseAsString,
    flowVersion: parseAsInteger,
  });
  return (
    <>
      <SaveButton />
      <button onClick={() => setIsBuilderOpen(false)}>Leave</button>
      <button onClick={() => setIsBuilderOpen(true)}>Come back</button>
      {["one", "two"].map((flowID) => (
        <button
          key={flowID}
          onClick={() => void setQuery({ flowID, flowVersion: null })}
        >
          Open {flowID}
        </button>
      ))}
      <button onClick={() => void setQuery({ flowID: "one", flowVersion: 1 })}>
        Open one version 1
      </button>
      {isBuilderOpen && <BuilderPage key={organization} />}
    </>
  );
}

function openBuilder(flowID?: string) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <NuqsTestingAdapter hasMemory searchParams={flowID ? { flowID } : {}}>
        <OnboardingProvider>
          <TooltipProvider>
            <App />
          </TooltipProvider>
        </OnboardingProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );
}

function press(name: string) {
  return userEvent.click(screen.getByRole("button", { name }));
}

function inputs() {
  return useNodeStore
    .getState()
    .nodes.map((node) => node.data.hardcodedValues.input);
}

async function shown(flowID: string) {
  await waitFor(
    () => expect(useNodeStore.getState().nodes[0]?.id).toBe(`${flowID}-1`),
    WAIT,
  );
  // The builder looks for a draft 100 ms after the canvas is filled.
  await act(() => new Promise((resolve) => setTimeout(resolve, 200)));
}

function edit(value: string) {
  act(() => {
    const { nodes, updateNodeData } = useNodeStore.getState();
    updateNodeData(nodes[0].id, { hardcodedValues: { input: value } });
  });
}

function draftOf(id: string) {
  const draft = drafts.get(id) as BuilderDraft | undefined;
  return draft?.nodes.map((node) => node.data.hardcodedValues.input);
}

function findRestore() {
  return screen.findByRole("button", { name: "Restore changes" }, WAIT);
}

/** Time enough for the builder to offer a draft, had it one to offer. */
async function expectNothingToRestore() {
  await act(() => new Promise((resolve) => setTimeout(resolve, 500)));
  expect(screen.queryByRole("button", { name: "Restore changes" })).toBeNull();
}

/** Puts a block with `value` on a new workflow's canvas. */
async function build(value: string) {
  await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
  act(() => {
    const [node] = blockNodes;
    useNodeStore
      .getState()
      .setNodes([
        { ...node, data: { ...node.data, hardcodedValues: { input: value } } },
      ]);
    useEdgeStore.getState().setEdges([]);
  });
}

function openOrganization(id: string) {
  act(() =>
    useOrgTeamStore.setState({
      activeOrgID: id,
      activeTeamID: null,
      isLoaded: true,
    }),
  );
}

beforeEach(() => {
  drafts.clear();
  versions.clear();
  versions.set("one", [workflow("one", 1, "first")]);
  versions.set("two", [workflow("two", 1, "other")]);
  setTabIntroSeen("build", "user-1");
  useAuthStore.setState({
    user: { id: "user-1", email: "builder@example.com" } as User,
  });
  openOrganization("org-1");
  server.use(
    getGetV2GetSpecificBlocksMockHandler200([BLOCK]),
    getGetV1ListUserGraphsMockHandler200([]),
    http.get("*/api/graphs/:id", ({ params, request }) => {
      const all = versions.get(String(params.id)) ?? [];
      const version = new URL(request.url).searchParams.get("version");
      const found = version
        ? all.find((graph) => graph.version === Number(version))
        : all.at(-1);
      return HttpResponse.json(found ?? { detail: "Not found" }, {
        status: found ? 200 : 404,
      });
    }),
    http.post("*/api/graphs", async ({ request }) => {
      const { graph } = (await request.json()) as { graph: GraphModel };
      const saved = workflow(
        "three",
        1,
        String(graph.nodes?.[0].input_default?.input),
      );
      versions.set("three", [saved]);
      return HttpResponse.json(saved);
    }),
    http.put("*/api/graphs/:id", async ({ params, request }) => {
      const id = String(params.id);
      const sent = (await request.json()) as GraphModel;
      const all = versions.get(id)!;
      const saved = workflow(
        id,
        all.length + 1,
        String(sent.nodes?.[0].input_default?.input),
      );
      all.push(saved);
      return HttpResponse.json({ graph: saved, skipped_webhook_presets: [] });
    }),
  );
});

afterEach(() => {
  vi.restoreAllMocks();
  window.sessionStorage.clear();
  useAuthStore.setState({ user: null });
  useOrgTeamStore.setState({
    activeOrgID: null,
    activeTeamID: null,
    isLoaded: false,
  });
});

test("an edit made just before leaving is offered on the way back", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");

  await press("Leave");
  expect(inputs()).toEqual([]);
  await press("Come back");

  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual(["edited", "second"]));
});

test("an edit made just before opening another workflow stays with its own", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");

  await press("Open two");
  await shown("two");
  await press("Leave");

  expect([...drafts.keys()]).toEqual(["one"]);
  expect(draftOf("one")).toEqual(["edited", "second"]);
});

test("an edit made just before opening another version is kept on its own version", async () => {
  versions.get("one")!.push(workflow("one", 2, "second save"));
  openBuilder("one");
  await waitFor(
    () => expect(inputs()).toEqual(["second save", "second"]),
    WAIT,
  );
  await act(() => new Promise((resolve) => setTimeout(resolve, 200)));
  edit("edited");

  await press("Open one version 1");
  await waitFor(() => expect(inputs()).toEqual(["first", "second"]), WAIT);

  expect(draftOf("one")).toEqual(["edited", "second"]);
  expect(drafts.get("one")).toMatchObject({ flowVersion: 2 });
  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual(["edited", "second"]));
});

test("a new workflow is offered in the organization it was made in alone", async () => {
  openBuilder();
  await build("made in org-1");

  openOrganization("org-2");
  await expectNothingToRestore();
  await build("made in org-2");
  openOrganization("org-1");

  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual(["made in org-1"]));
});

test("an edit is written at once when the tab is hidden, as it is on the way out", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");

  vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden");
  act(() => {
    document.dispatchEvent(new Event("visibilitychange"));
  });

  expect(draftOf("one")).toEqual(["edited", "second"]);
});

test("leaving without an edit keeps a draft that was offered and not answered", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");
  await press("Leave");
  await press("Come back");
  await findRestore();

  await press("Leave");

  expect(draftOf("one")).toEqual(["edited", "second"]);
});

test("a saved edit leaves no draft behind, and a later one is kept on the version saved", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");
  await press("Save it");
  await waitFor(() => expect(versions.get("one")).toHaveLength(2), WAIT);
  await waitFor(
    () => expect(useGraphStore.getState().loadedGraph?.version).toBe(2),
    WAIT,
  );
  await act(() => new Promise((resolve) => setTimeout(resolve, 200)));
  expect([...drafts.keys()]).toEqual([]);

  edit("edited again");
  await press("Leave");

  expect(drafts.get("one")).toMatchObject({ flowVersion: 2 });
});

test("a new workflow leaves no draft behind once it is saved", async () => {
  openBuilder();
  await build("brand new");
  await press("Save it");
  await shown("three");
  await press("Leave");
  cleanup();

  openBuilder();
  await expectNothingToRestore();
  expect(draftOf("three")).toBeUndefined();
});

const EARLIER = "Made on an earlier version. Saving them creates a new one.";

test("a draft from before a newer save is offered as one, and saved as a new version", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");
  await press("Leave");
  expect(drafts.get("one")).toMatchObject({ flowVersion: 1 });

  // A teammate or Otto, say.
  versions.get("one")!.push(workflow("one", 2, "saved since"));
  cleanup();
  openBuilder("one");
  await shown("one");

  const restore = await findRestore();
  expect(screen.getByText(EARLIER)).toBeDefined();
  expect(inputs()).toEqual(["saved since", "second"]);

  await userEvent.click(restore);
  await waitFor(() => expect(inputs()).toEqual(["edited", "second"]));
  await press("Save it");

  await waitFor(() => expect(versions.get("one")).toHaveLength(3), WAIT);
  expect(
    versions.get("one")!.map((graph) => graph.nodes?.[0].input_default?.input),
  ).toEqual(["first", "saved since", "edited"]);
});

test("a draft on the version shown says nothing of an earlier one", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");
  await press("Leave");
  await press("Come back");

  await findRestore();
  expect(screen.queryByText(EARLIER)).toBeNull();
});

test("a restored draft still says which version it was made on after leaving again", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");
  await press("Leave");
  versions.get("one")!.push(workflow("one", 2, "saved since"));
  cleanup();
  openBuilder("one");
  await shown("one");
  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual(["edited", "second"]));

  await press("Leave");
  await press("Come back");

  await findRestore();
  expect(screen.getByText(EARLIER)).toBeDefined();
});

/** Opens workflow one with "edited" waiting as its draft, and the popup up. */
async function openWithDraft() {
  openBuilder("one");
  await shown("one");
  edit("edited");
  await press("Leave");
  await press("Come back");
  await shown("one");
  await findRestore();
  // The popup listens for clicks outside it a moment after it opens.
  await act(() => new Promise((resolve) => setTimeout(resolve, 200)));
}

async function expectPopupClosed() {
  await waitFor(() =>
    expect(
      screen.queryByRole("button", { name: "Restore changes" }),
    ).toBeNull(),
  );
}

const CLOSE = [
  ["a click outside it", () => userEvent.click(document.body)],
  ["Escape", () => userEvent.keyboard("{Escape}")],
] as const;

test.each(CLOSE)(
  "%s only closes the popup, and the draft is offered again next time",
  async (_how, close) => {
    await openWithDraft();

    await close();
    await expectPopupClosed();
    expect(draftOf("one")).toEqual(["edited", "second"]);

    // Looking around: a block picked and moved, which edits nothing.
    act(() => {
      const { nodes, setNodes } = useNodeStore.getState();
      setNodes(
        nodes.map((node) => ({
          ...node,
          selected: true,
          position: { x: node.position.x + 50, y: 50 },
        })),
      );
    });
    await press("Leave");
    expect(draftOf("one")).toEqual(["edited", "second"]);

    await press("Come back");
    await userEvent.click(await findRestore());
    await waitFor(() => expect(inputs()).toEqual(["edited", "second"]));
  },
);

test("an edit made after closing the popup replaces the draft", async () => {
  await openWithDraft();
  await userEvent.keyboard("{Escape}");
  await expectPopupClosed();

  edit("new edit");
  await press("Leave");

  expect(draftOf("one")).toEqual(["new edit", "second"]);
});

test("an edit undone after closing the popup leaves the draft as it was", async () => {
  await openWithDraft();
  await userEvent.keyboard("{Escape}");
  await expectPopupClosed();

  edit("new edit");
  edit("first");
  await press("Leave");

  expect(draftOf("one")).toEqual(["edited", "second"]);
});

test("Discard changes deletes the draft", async () => {
  await openWithDraft();

  await press("Discard changes");
  await expectPopupClosed();
  expect(drafts.has("one")).toBe(false);

  await press("Leave");
  await press("Come back");
  await shown("one");
  await expectNothingToRestore();
});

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
import { getTempFlowId } from "@/services/builder-draft/draft-service";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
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
const writes = vi.hoisted(() => ({ before: async () => {} }));
// The drafts the builder has looked for since the last `shown`.
const lookups = vi.hoisted(() => new Set<string>());
vi.mock("@/lib/dexie/db", () => ({
  DRAFT_EXPIRY_MS: 24 * 60 * 60 * 1000,
  db: {
    drafts: {
      put: async (draft: { id: string }) => {
        const stored = structuredClone(draft);
        await writes.before();
        drafts.set(draft.id, stored);
      },
      get: async (id: string) => {
        lookups.add(id);
        return drafts.get(id);
      },
      delete: async (id: string) => {
        drafts.delete(id);
      },
    },
  },
  cleanupExpiredDrafts: async () => 0,
  deleteDraftIf: async (id: string, condition: (draft: unknown) => boolean) => {
    const draft = drafts.get(id);
    return draft && condition(draft) && drafts.delete(id) ? 1 : 0;
  },
}));

const BLOCK: BlockInfo = {
  id: "1ff065e9-88e8-4358-9d82-8dc91f622ba9",
  name: "Store Value",
  description: "Forwards its input as its output.",
  inputSchema: {
    type: "object",
    properties: {
      input: { title: "Input", type: "string" },
      // The workflows below don't set it, so the block fills it in.
      mode: { title: "Mode", type: "string", default: "fast" },
    },
  },
  outputSchema: { type: "object", properties: { output: { title: "Output" } } },
  costs: [],
  categories: [],
  contributors: [],
  staticOutput: true,
  uiType: "Standard",
};
const WAIT = { timeout: 10_000 };
const EARLIER = "Made on an earlier version. Saving them creates a new one.";
const versions = new Map<string, GraphModel[]>();
let beforeSave = () => Promise.resolve();
let beforeLoad = () => Promise.resolve();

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

/** Waits until workflow `flowID` is on the canvas, with `input` in its first
 *  block if given, and the builder has looked for a draft of it. */
async function shown(flowID: string, input?: string) {
  await waitFor(() => {
    const [node] = useNodeStore.getState().nodes;
    expect(node?.id).toBe(`${flowID}-1`);
    if (input) expect(node.data.hardcodedValues.input).toBe(input);
    expect(lookups.has(flowID)).toBe(true);
  }, WAIT);
  await act(async () => {});
  lookups.clear();
}

function edit(value: string) {
  act(() => {
    const { nodes, updateNodeData } = useNodeStore.getState();
    updateNodeData(nodes[0].id, { hardcodedValues: { input: value } });
  });
}

function hideTab() {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden");
  act(() => {
    document.dispatchEvent(new Event("visibilitychange"));
  });
}

/** Workflow two's draft from an earlier visit. */
function draftOfTwo() {
  const nodes = workflow("two", 1, "waiting").nodes!.map((node) =>
    convertNodesPlusBlockInfoIntoCustomNodes(node, BLOCK),
  );
  return {
    id: "two",
    ownerId: "user-1",
    nodes,
    edges: [],
    graphSchemas: { input: null, credentials: null, output: null },
    nodeCounter: 2,
    savedAt: Date.now(),
    flowVersion: 1,
  };
}

/** Holds every save from here on; each is let through by calling its entry. */
function holdSaves() {
  const saves: (() => void)[] = [];
  beforeSave = () => new Promise<void>((resolve) => saves.push(resolve));
  return saves;
}

function draftOf(id: string) {
  const draft = drafts.get(id) as BuilderDraft | undefined;
  return draft?.nodes.map((node) => node.data.hardcodedValues.input);
}

function expectDraft(id: string, values: string[]) {
  return waitFor(() => expect(draftOf(id)).toEqual(values));
}

function findRestore() {
  return screen.findByRole("button", { name: "Restore changes" }, WAIT);
}

async function expectNothingToRestore() {
  await act(async () => {});
  expect(screen.queryByRole("button", { name: "Restore changes" })).toBeNull();
}

/** Puts a block with `value` on a new workflow's canvas. */
async function build(value: string) {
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
  lookups.clear();
  versions.clear();
  beforeSave = () => Promise.resolve();
  beforeLoad = () => Promise.resolve();
  writes.before = async () => {};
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
    http.get("*/api/graphs/:id", async ({ params, request }) => {
      await beforeLoad();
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
      await beforeSave();
      const saved = workflow(
        "three",
        1,
        String(graph.nodes?.[0].input_default?.input),
      );
      saved.nodes = saved.nodes?.slice(0, 1);
      saved.links = [];
      versions.set("three", [saved]);
      return HttpResponse.json(saved);
    }),
    http.put("*/api/graphs/:id", async ({ params, request }) => {
      const id = String(params.id);
      const sent = (await request.json()) as GraphModel;
      await beforeSave();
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

  await expectDraft("one", ["edited", "second"]);
  expect([...drafts.keys()]).toEqual(["one"]);
});

test("an edit made just before opening another version is kept on its own version", async () => {
  versions.get("one")!.push(workflow("one", 2, "second save"));
  openBuilder("one");
  await shown("one", "second save");
  edit("edited");

  await press("Open one version 1");
  await shown("one", "first");

  await expectDraft("one", ["edited", "second"]);
  await waitFor(() =>
    expect(drafts.get("one")).toMatchObject({ flowVersion: 2 }),
  );
  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual(["edited", "second"]));
});

test("a new workflow is offered in the organization it was made in alone", async () => {
  openBuilder();
  await build("made in org-1");

  openOrganization("org-2");
  // With no unsaved workflow of its own, it has nothing to look for.
  expect(getTempFlowId("org-2")).toBeNull();
  await build("made in org-2");
  openOrganization("org-1");

  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual(["made in org-1"]));
});

test("an edit is written at once when the tab is hidden, as it is on the way out", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");

  hideTab();

  await expectDraft("one", ["edited", "second"]);
});

test("closing or reloading the tab writes an edit too", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");

  act(() => {
    window.dispatchEvent(new Event("beforeunload"));
  });

  await expectDraft("one", ["edited", "second"]);
});

test("leaving without an edit keeps a draft that was offered and not answered", async () => {
  await openWithDraft();

  await press("Leave");

  await expectDraft("one", ["edited", "second"]);
});

test("a saved edit leaves no draft behind, and a later one is kept on the version saved", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");
  await press("Save it");
  await waitFor(() => expect(versions.get("one")).toHaveLength(2), WAIT);
  await shown("one", "edited");
  expect(useGraphStore.getState().loadedGraph?.version).toBe(2);
  await waitFor(() => expect([...drafts.keys()]).toEqual([]));

  edit("edited again");
  await press("Leave");

  await waitFor(() =>
    expect(drafts.get("one")).toMatchObject({ flowVersion: 2 }),
  );
});

test("a new workflow leaves no draft behind once it is saved", async () => {
  openBuilder();
  await build("brand new");
  await press("Save it");
  await shown("three");
  await press("Leave");
  await expectNothingToRestore();

  await waitFor(() => expect([...drafts.keys()]).toEqual([]));
  expect(getTempFlowId("org-1")).toBeNull();
});

test("an edit made during a new workflow's first save is kept as that workflow's", async () => {
  openBuilder();
  await build("brand new");
  const saves = holdSaves();
  await press("Save it");
  await waitFor(() => expect(saves).toHaveLength(1));
  edit("made since");

  let load = () => {};
  const held = new Promise<void>((resolve) => (load = resolve));
  beforeLoad = () => held;

  await act(async () => saves[0]());
  // Stored, and still on the canvas, while the saved workflow loads.
  await waitFor(() => expect([...drafts.keys()]).toEqual(["three"]));
  await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
  expect(inputs()).toEqual(["made since"]);
  await act(async () => load());
  await shown("three", "brand new");

  expect([...drafts.keys()]).toEqual(["three"]);
  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual(["made since"]));
});

test("a save that lands after another workflow was opened costs that one no edit", async () => {
  openBuilder("one");
  await shown("one");
  const saves = holdSaves();
  edit("edited");
  await press("Save it");
  await waitFor(() => expect(saves).toHaveLength(1));
  await press("Open two");
  await shown("two");
  edit("edited in two");

  await act(async () => saves[0]());
  await waitFor(() => expect(versions.get("one")).toHaveLength(2), WAIT);
  await press("Leave");

  await expectDraft("two", ["edited in two", "second"]);
});

test("an edit undone after its draft was written isn't offered", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");
  hideTab();
  await expectDraft("one", ["edited", "second"]);

  edit("first");
  await press("Leave");
  await press("Come back");
  await shown("one");

  await expectNothingToRestore();
});

test("deleting every block is an edit, and is offered", async () => {
  openBuilder("one");
  await shown("one");
  act(() => {
    useNodeStore.getState().setNodes([]);
    useEdgeStore.getState().setEdges([]);
  });

  await press("Leave");
  await press("Come back");
  await shown("one");

  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual([]));
});

test("a write from the last workflow that ends late costs the next one no draft", async () => {
  drafts.set("two", draftOfTwo());
  openBuilder("one");
  await shown("one");
  let finish = () => {};
  writes.before = () => new Promise<void>((resolve) => (finish = resolve));
  edit("edited");
  hideTab();

  await press("Open two");
  await shown("two");
  await findRestore();
  await act(async () => finish());
  writes.before = async () => {};
  await press("Leave");

  await expectDraft("two", ["waiting", "second"]);
});

test("a save that fails leaves what it sent as the draft", async () => {
  server.use(
    http.put("*/api/graphs/:id", () =>
      HttpResponse.json({ detail: "Down" }, { status: 500 }),
    ),
  );
  openBuilder("one");
  await shown("one");
  edit("edited");
  await press("Save it");
  await expectDraft("one", ["edited", "second"]);

  await press("Leave");
  await press("Come back");

  await findRestore();
});

test("saving on from an autosaved edit leaves no draft of the step between", async () => {
  openBuilder("one");
  await shown("one");
  edit("halfway");
  hideTab();
  await expectDraft("one", ["halfway", "second"]);
  edit("done");

  await press("Save it");
  await shown("one", "done");

  await waitFor(() => expect(drafts.has("one")).toBe(false));
});

test("a draft from before a newer save is offered as one, and saved as a new version", async () => {
  openBuilder("one");
  await shown("one");
  edit("edited");
  await press("Leave");
  await waitFor(() =>
    expect(drafts.get("one")).toMatchObject({ flowVersion: 1 }),
  );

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
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    await press("Come back");
    await shown("one");
    await findRestore();
    // The popup listens for clicks outside it 100 ms after it opens.
    await act(() => vi.advanceTimersByTimeAsync(100));
  } finally {
    vi.useRealTimers();
  }
}

async function expectPopupClosed() {
  await waitFor(() =>
    expect(
      screen.queryByRole("button", { name: "Restore changes" }),
    ).toBeNull(),
  );
}

async function clickCanvas() {
  const canvas = document.querySelector(".react-flow__pane");
  if (!canvas) throw new Error("the builder has no canvas");
  // Panning reads the window from the event, which user-event leaves out.
  for (const type of ["mousedown", "mouseup"]) {
    const press = new MouseEvent(type, { bubbles: true, cancelable: true });
    Object.defineProperty(press, "view", { value: window });
    fireEvent(canvas, press);
  }
}

const CLOSE = [
  ["a click outside it", () => userEvent.click(document.body)],
  // The canvas keeps its mouse presses to itself, for panning.
  ["a click on the empty canvas", clickCanvas],
  ["Escape", () => userEvent.keyboard("{Escape}")],
] as const;

test.each(CLOSE)(
  "%s only closes the popup, and the draft is offered again next time",
  async (_how, close) => {
    await openWithDraft();

    await close();
    await expectPopupClosed();
    await expectDraft("one", ["edited", "second"]);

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
    await expectDraft("one", ["edited", "second"]);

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

  await expectDraft("one", ["new edit", "second"]);
});

test("an edit undone after closing the popup leaves the draft as it was", async () => {
  await openWithDraft();
  await userEvent.keyboard("{Escape}");
  await expectPopupClosed();

  edit("new edit");
  edit("first");
  await press("Leave");

  await expectDraft("one", ["edited", "second"]);
});

test("Discard changes deletes the draft", async () => {
  await openWithDraft();

  await press("Discard changes");
  await expectPopupClosed();
  await waitFor(() => expect(drafts.has("one")).toBe(false));

  await press("Leave");
  await press("Come back");
  await shown("one");
  await expectNothingToRestore();
});

test("a save still on its way keeps its edit as a draft when an earlier one lands", async () => {
  openBuilder("one");
  await shown("one");
  const saves = holdSaves();
  edit("saved first");
  await press("Save it");
  await waitFor(() => expect(saves).toHaveLength(1));
  edit("saved second");
  await press("Save it");
  await waitFor(() => expect(saves).toHaveLength(2));

  await act(async () => saves[0]());
  await waitFor(() => expect(versions.get("one")).toHaveLength(2), WAIT);
  await waitFor(() => expect(drafts.has("one")).toBe(true), WAIT);

  await expectDraft("one", ["saved second", "second"]);
  await act(async () => saves[1]());
  await shown("one", "saved second");
});

test("a block added to a blank workflow and removed again isn't offered", async () => {
  versions.set("two", [
    { ...workflow("two", 1, ""), nodes: [], links: [] } as GraphModel,
  ]);
  openBuilder("two");
  await waitFor(
    () => expect(useGraphStore.getState().loadedGraph?.id).toBe("two"),
    WAIT,
  );
  await build("added");
  hideTab();
  await expectDraft("two", ["added"]);

  act(() => useNodeStore.getState().setNodes([]));
  await press("Leave");

  await expectDraft("two", []);
  lookups.clear();
  await press("Come back");
  await waitFor(() => expect(lookups.has("two")).toBe(true), WAIT);
  await expectNothingToRestore();
});

test("an edit made the moment the workflow appears is kept", async () => {
  openBuilder("one");
  await new Promise<void>((resolve) => {
    const unsubscribe = useGraphStore.subscribe(({ loadedGraph }) => {
      if (loadedGraph?.id !== "one") return;
      unsubscribe();
      resolve();
    });
  });
  fireEvent.keyDown(document.body, { key: "e" });
  edit("quick edit");
  await shown("one");

  await press("Leave");

  await expectDraft("one", ["quick edit", "second"]);
});

test("an edit made after saving is kept when the saved version replaces it", async () => {
  openBuilder("one");
  await shown("one");
  const saves = holdSaves();
  edit("saved");
  await press("Save it");
  await waitFor(() => expect(saves).toHaveLength(1));
  edit("made since");

  await act(async () => saves[0]());

  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual(["made since", "second"]));
});

test("a block added to a blank workflow is offered on the way back", async () => {
  versions.set("two", [
    { ...workflow("two", 1, ""), nodes: [], links: [] } as GraphModel,
  ]);
  openBuilder("two");
  await waitFor(
    () => expect(useGraphStore.getState().loadedGraph?.id).toBe("two"),
    WAIT,
  );
  await build("added");
  await press("Leave");
  await expectDraft("two", ["added"]);

  await press("Come back");

  await userEvent.click(await findRestore());
  await waitFor(() => expect(inputs()).toEqual(["added"]));
});

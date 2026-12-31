import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Stale query state: the URL still points at the version that existed BEFORE
// this run's save (flowVersion: 1). The save below bumps it to version 2.
const mockSetQueryStates = vi.fn();
vi.mock("nuqs", () => ({
  parseAsBoolean: {},
  parseAsString: {},
  parseAsInteger: {},
  useQueryStates: vi.fn(() => [
    { flowID: "graph-1", flowVersion: 1, flowExecutionID: null },
    mockSetQueryStates,
  ]),
}));

const mockToast = vi.fn();
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: mockToast }),
}));

// saveGraph returns the freshly-saved graph model (new version) — mirroring the
// real hook. The regression is that the run must use THIS version, not the
// stale closure value.
const mockSaveGraph = vi.fn();
vi.mock("@/app/(platform)/build/hooks/useSaveGraph", () => ({
  useSaveGraph: () => ({ saveGraph: mockSaveGraph, isSaving: false }),
}));

const graphLoad = vi.hoisted(() => ({
  showsSavedGraph: vi.fn(() => false),
  waitForLoadedGraph: vi.fn(),
  isSaveCancelled: vi.fn(() => false),
}));
vi.mock("@/app/(platform)/build/helpers/waitForLoadedGraph", () => graphLoad);

const mockExecuteGraph = vi.fn();
const mockStopGraph = vi.fn();
interface ExecutionVariables {
  data: { dry_run?: boolean };
}

interface ExecutionOptions {
  mutation: {
    onSuccess: (
      response: { status: number; data: Record<string, unknown> },
      variables: ExecutionVariables,
    ) => void;
  };
}

vi.mock("@/app/api/__generated__/endpoints/graphs/graphs", () => ({
  usePostV1ExecuteGraphAgent: (options: ExecutionOptions) => ({
    async mutateAsync(variables: ExecutionVariables) {
      const response = await mockExecuteGraph(variables);
      options.mutation.onSuccess(response, variables);
      return response;
    },
    isPending: false,
  }),
  usePostV1StopGraphExecution: () => ({
    mutateAsync: mockStopGraph,
    isPending: false,
  }),
}));

const graphState = {
  hasInputs: () => false,
  hasCredentials: () => false,
  setIsGraphRunning: vi.fn(),
};
vi.mock("@/app/(platform)/build/stores/graphStore", () => ({
  useGraphStore: (selector: (s: typeof graphState) => unknown) =>
    selector(graphState),
}));

const nodeState = {
  setNodeErrorsForBackendId: vi.fn(),
  clearAllNodeErrors: vi.fn(),
  cleanNodesStatuses: vi.fn(),
  clearAllNodeExecutionResults: vi.fn(),
  nodes: [],
  updateNodeErrors: vi.fn(),
};
vi.mock("@/app/(platform)/build/stores/nodeStore", () => ({
  useNodeStore: Object.assign(
    (selector: (s: typeof nodeState) => unknown) => selector(nodeState),
    { getState: () => nodeState },
  ),
}));

const tutorialState = {
  forceOpenRunInputDialog: false,
  setForceOpenRunInputDialog: vi.fn(),
};
vi.mock("@/app/(platform)/build/stores/tutorialStore", () => ({
  useTutorialStore: (selector: (s: typeof tutorialState) => unknown) =>
    selector(tutorialState),
}));

import { useRunGraph } from "./useRunGraph";

describe("useRunGraph", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    graphLoad.showsSavedGraph.mockReset().mockReturnValue(false);
    graphLoad.isSaveCancelled.mockReset().mockReturnValue(false);
    graphLoad.waitForLoadedGraph.mockReset();
    mockExecuteGraph.mockResolvedValue({
      status: 200,
      data: { id: "run-1", graph_id: "graph-1" },
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("runs the version returned by the save, not the stale closure version", async () => {
    // Save creates a new version (2) even though the closure still holds v1.
    mockSaveGraph.mockResolvedValue({ id: "graph-1", version: 2 });

    const { result } = renderHook(() => useRunGraph());

    await act(async () => {
      await result.current.handleRunGraph();
    });

    expect(mockExecuteGraph).toHaveBeenCalledWith(
      expect.objectContaining({ graphId: "graph-1", graphVersion: 2 }),
    );
  });

  it("runs the unchanged version when the save reports no changes", async () => {
    // No new version created — saveGraph resolves with the existing graph
    // (mirrors useSaveGraph's no-op branch, which returns `graph`, not
    // undefined). The run must target that same, matching version.
    mockSaveGraph.mockResolvedValue({ id: "graph-1", version: 1 });

    const { result } = renderHook(() => useRunGraph());

    await act(async () => {
      await result.current.handleRunGraph();
    });

    expect(mockExecuteGraph).toHaveBeenCalledWith(
      expect.objectContaining({ graphId: "graph-1", graphVersion: 1 }),
    );
  });

  it("does not run anything when the save is refused", async () => {
    // A refused save resolves to null after telling the user why; running
    // the URL's version would run the graph from before their edits.
    mockSaveGraph.mockResolvedValue(null);

    const { result } = renderHook(() => useRunGraph());

    await act(async () => {
      await result.current.handleRunGraph();
    });

    expect(mockExecuteGraph).not.toHaveBeenCalled();
    expect(graphState.setIsGraphRunning).not.toHaveBeenCalled();
  });

  it("stays busy until the saved graph loads and the dialog opens", async () => {
    vi.spyOn(graphState, "hasCredentials").mockReturnValue(true);
    mockSaveGraph.mockResolvedValue({ id: "graph-1", version: 2 });
    let finishLoading!: () => void;
    const loading = new Promise<void>((resolve) => {
      finishLoading = resolve;
    });
    graphLoad.waitForLoadedGraph.mockReturnValueOnce(loading);
    const { result } = renderHook(() => useRunGraph());

    let run!: Promise<void>;
    await act(async () => {
      run = result.current.handleRunGraph();
    });
    try {
      expect(graphLoad.waitForLoadedGraph).toHaveBeenCalledWith("graph-1", 2);
      expect(result.current.isSaving).toBe(true);
      expect(result.current.openRunInputDialog).toBe(false);
    } finally {
      await act(async () => {
        finishLoading();
        await run;
      });
    }
    expect(result.current.isSaving).toBe(false);
    expect(result.current.openRunInputDialog).toBe(true);
  });

  it("reports a load failure and waits for the saved version again on retry", async () => {
    vi.spyOn(graphState, "hasCredentials").mockReturnValue(true);
    mockSaveGraph.mockResolvedValue({ id: "graph-1", version: 2 });
    graphLoad.waitForLoadedGraph.mockRejectedValueOnce(
      new Error("Workflow failed to load"),
    );
    const { result } = renderHook(() => useRunGraph());

    await act(async () => {
      await result.current.handleRunGraph();
    });
    expect(result.current.openRunInputDialog).toBe(false);
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({ variant: "destructive" }),
    );

    await act(async () => {
      await result.current.handleRunGraph();
    });
    expect(graphLoad.waitForLoadedGraph).toHaveBeenNthCalledWith(
      2,
      "graph-1",
      2,
    );
    expect(mockToast).toHaveBeenCalledTimes(1);
    expect(result.current.openRunInputDialog).toBe(true);
  });

  it("leaves the dialog closed without a toast when loading is cancelled", async () => {
    vi.spyOn(graphState, "hasCredentials").mockReturnValue(true);
    mockSaveGraph.mockResolvedValue({ id: "graph-1", version: 2 });
    const cancelled = new Error("Save cancelled");
    graphLoad.waitForLoadedGraph.mockRejectedValueOnce(cancelled);
    graphLoad.isSaveCancelled.mockReturnValueOnce(true);
    const { result } = renderHook(() => useRunGraph());

    await act(async () => {
      await result.current.handleRunGraph();
    });

    expect(graphLoad.isSaveCancelled).toHaveBeenCalledWith(cancelled);
    expect(mockToast).not.toHaveBeenCalled();
    expect(result.current.isSaving).toBe(false);
    expect(result.current.openRunInputDialog).toBe(false);
    expect(mockExecuteGraph).not.toHaveBeenCalled();
  });

  it("opens the dialog without waiting when the saved version is already loaded", async () => {
    vi.spyOn(graphState, "hasCredentials").mockReturnValue(true);
    const saved = { id: "graph-1", version: 2 };
    mockSaveGraph.mockResolvedValue(saved);
    graphLoad.showsSavedGraph.mockReturnValueOnce(true);
    const { result } = renderHook(() => useRunGraph());

    await act(async () => {
      await result.current.handleRunGraph();
    });

    expect(graphLoad.showsSavedGraph).toHaveBeenCalledWith(saved);
    expect(graphLoad.waitForLoadedGraph).not.toHaveBeenCalled();
    expect(result.current.runTarget).toEqual({
      graphID: "graph-1",
      graphVersion: 2,
    });
    expect(result.current.openRunInputDialog).toBe(true);
  });

  it("sends a simulation as a dry run", async () => {
    mockSaveGraph.mockResolvedValue({ id: "graph-1", version: 1 });
    const { result } = renderHook(() => useRunGraph());

    await act(async () => {
      await result.current.handleRunGraph({ dryRun: true });
    });

    expect(mockExecuteGraph).toHaveBeenCalledWith(
      expect.objectContaining({
        data: expect.objectContaining({ dry_run: true }),
      }),
    );
  });
});

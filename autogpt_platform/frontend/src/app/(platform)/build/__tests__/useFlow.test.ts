import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";

const mockScreenToFlowPosition = vi.fn((pos: { x: number; y: number }) => pos);
const mockFitView = vi.fn();

vi.mock("@xyflow/react", async () => {
  const actual = await vi.importActual("@xyflow/react");
  return {
    ...actual,
    useReactFlow: () => ({
      screenToFlowPosition: mockScreenToFlowPosition,
      fitView: mockFitView,
    }),
  };
});

const mockPush = vi.fn();
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: mockPush }),
}));

const mockToast = vi.fn();
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: mockToast }),
}));

const mockSetQueryStates = vi.fn();
let mockQueryStateValues: {
  flowID: string | null;
  flowVersion: number | null;
  flowExecutionID: string | null;
} = {
  flowID: null,
  flowVersion: null,
  flowExecutionID: null,
};

vi.mock("nuqs", () => ({
  parseAsString: {},
  parseAsInteger: {},
  useQueryStates: vi.fn(() => [mockQueryStateValues, mockSetQueryStates]),
}));

let mockGraphLoading = false;
let mockBlocksLoading = false;
let mockGraphError: unknown = undefined;
let mockGraph: { id: string; version: number } | undefined;

vi.mock("@/app/api/__generated__/endpoints/graphs/graphs", () => ({
  getGetV1GetExecutionDetailsQueryKey: vi.fn(() => ["execution-details"]),
  getGetV1ListUserGraphsQueryKey: vi.fn(() => ["user-graphs"]),
  getGetV1GetSpecificGraphQueryKey: vi.fn(() => ["specific-graph"]),
  useGetV1GetSpecificGraph: vi.fn(() => ({
    data: mockGraph,
    isLoading: mockGraphLoading,
    isError: !!mockGraphError,
    error: mockGraphError,
  })),
  useGetV1GetExecutionDetails: vi.fn(() => ({
    data: undefined,
  })),
  useGetV1ListUserGraphs: vi.fn(() => ({
    data: undefined,
  })),
}));

vi.mock("@/app/api/__generated__/endpoints/default/default", () => ({
  useGetV2GetSpecificBlocks: vi.fn(() => ({
    data: undefined,
    isLoading: mockBlocksLoading,
  })),
}));

vi.mock("@/app/api/helpers", () => ({
  okData: (res: { data: unknown }) => res?.data,
}));

vi.mock("../components/helper", () => ({
  convertNodesPlusBlockInfoIntoCustomNodes: vi.fn(),
}));

let mockIsReadOnly = false;

vi.mock("../hooks/useIsReadOnlyGraph", () => ({
  useIsReadOnlyGraph: vi.fn(() => ({
    isReadOnly: mockIsReadOnly,
    duplicate: vi.fn(),
    isDuplicating: false,
    canDuplicate: false,
  })),
}));

describe("useFlow", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.useFakeTimers({ shouldAdvanceTime: true });
    mockGraphLoading = false;
    mockBlocksLoading = false;
    mockGraphError = undefined;
    mockGraph = undefined;
    mockIsReadOnly = false;
    mockQueryStateValues = {
      flowID: null,
      flowVersion: null,
      flowExecutionID: null,
    };
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  describe("loading states", () => {
    it("returns isFlowContentLoading true when graph is loading", async () => {
      mockGraphLoading = true;
      mockQueryStateValues = {
        flowID: "test-flow",
        flowVersion: 1,
        flowExecutionID: null,
      };

      const { useFlow } = await import("../components/FlowEditor/Flow/useFlow");
      const { result } = renderHook(() => useFlow());

      expect(result.current.isFlowContentLoading).toBe(true);
    });

    it("returns isFlowContentLoading true when blocks are loading", async () => {
      mockBlocksLoading = true;
      mockQueryStateValues = {
        flowID: "test-flow",
        flowVersion: 1,
        flowExecutionID: null,
      };

      const { useFlow } = await import("../components/FlowEditor/Flow/useFlow");
      const { result } = renderHook(() => useFlow());

      expect(result.current.isFlowContentLoading).toBe(true);
    });

    it("returns isFlowContentLoading false when neither is loading", async () => {
      const { useFlow } = await import("../components/FlowEditor/Flow/useFlow");
      const { result } = renderHook(() => useFlow());

      expect(result.current.isFlowContentLoading).toBe(false);
    });
  });

  describe("initial load completion", () => {
    it("marks initial load complete for new flows without flowID", async () => {
      const { useFlow } = await import("../components/FlowEditor/Flow/useFlow");
      const { result } = renderHook(() => useFlow());

      expect(result.current.isInitialLoadComplete).toBe(false);

      await act(async () => {
        vi.advanceTimersByTime(300);
      });

      expect(result.current.isInitialLoadComplete).toBe(true);
    });
  });

  describe("read-only lock", () => {
    it("defaults to unlocked and allows toggling for owned graphs", async () => {
      const { useFlow } = await import("../components/FlowEditor/Flow/useFlow");
      const { result } = renderHook(() => useFlow());

      expect(result.current.isReadOnly).toBe(false);
      expect(result.current.isLocked).toBe(false);

      act(() => {
        result.current.setIsLocked(true);
      });

      expect(result.current.isLocked).toBe(true);
    });

    it("forces the canvas locked and ignores unlock attempts when read-only", async () => {
      mockIsReadOnly = true;

      const { useFlow } = await import("../components/FlowEditor/Flow/useFlow");
      const { result } = renderHook(() => useFlow());

      expect(result.current.isReadOnly).toBe(true);
      expect(result.current.isLocked).toBe(true);

      act(() => {
        result.current.setIsLocked(false);
      });

      expect(result.current.isLocked).toBe(true);
    });
  });

  describe("the version in the URL", () => {
    it.each([
      { url: "names none", flowVersion: null, writes: [[{ flowVersion: 2 }]] },
      // A write cancels a navigation under way, such as a switch to another
      // organization, which loads the workflow again on its way out.
      { url: "names the one loaded", flowVersion: 2, writes: [] },
    ])(
      "is written only when it changes: the URL $url",
      async ({ flowVersion, writes }) => {
        mockGraph = { id: "test-flow", version: 2 };
        mockQueryStateValues = {
          flowID: "test-flow",
          flowVersion,
          flowExecutionID: null,
        };

        const { useFlow } = await import(
          "../components/FlowEditor/Flow/useFlow"
        );
        renderHook(() => useFlow());

        expect(mockSetQueryStates.mock.calls).toEqual(writes);
      },
    );
  });

  describe("graph load failure", () => {
    it("toasts the reason and redirects to the library when the fetch fails", async () => {
      mockGraphError = new Error("not found");
      mockQueryStateValues = {
        flowID: "test-flow",
        flowVersion: 1,
        flowExecutionID: null,
      };

      const { useFlow } = await import("../components/FlowEditor/Flow/useFlow");
      renderHook(() => useFlow());

      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({ variant: "destructive" }),
      );
      expect(mockPush).toHaveBeenCalledWith("/library");
    });

    it("does nothing when there is no flowID to load", async () => {
      mockGraphError = new Error("not found");
      mockQueryStateValues = {
        flowID: null,
        flowVersion: null,
        flowExecutionID: null,
      };

      const { useFlow } = await import("../components/FlowEditor/Flow/useFlow");
      renderHook(() => useFlow());

      expect(mockToast).not.toHaveBeenCalled();
      expect(mockPush).not.toHaveBeenCalled();
    });

    it("does not toast or redirect when the graph loads successfully", async () => {
      mockQueryStateValues = {
        flowID: "test-flow",
        flowVersion: 1,
        flowExecutionID: null,
      };

      const { useFlow } = await import("../components/FlowEditor/Flow/useFlow");
      renderHook(() => useFlow());

      expect(mockToast).not.toHaveBeenCalled();
      expect(mockPush).not.toHaveBeenCalled();
    });
  });
});

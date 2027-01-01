import type { UnsavedWork } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { isSameCanvas } from "@/lib/dexie/draft-utils";
import { parseAsString, useQueryState } from "nuqs";
import { useShallow } from "zustand/react/shallow";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useNodeStore } from "../stores/nodeStore";

// What of the open workflow the server doesn't have: on the canvas, or in a
// draft the person was offered and hasn't restored or discarded.
export function useUnsavedWork(): UnsavedWork | null {
  const [flowID] = useQueryState("flowID", parseAsString);
  const { loadedGraph, savedCanvas, hasFoundDraft } = useGraphStore(
    useShallow((state) => ({
      loadedGraph: state.loadedGraph,
      savedCanvas: state.savedCanvas,
      hasFoundDraft: state.hasFoundDraft,
    })),
  );
  const edges = useEdgeStore((state) => state.edges);
  const isChanged = useNodeStore(
    (state) => !isSameCanvas(savedCanvas, { nodes: state.nodes, edges }),
  );
  // A saved workflow's blocks reach the canvas just before what was saved is
  // noted, and until then they aren't changes.
  const isLoading =
    flowID !== null &&
    (loadedGraph?.id !== flowID ||
      (savedCanvas === null && !!loadedGraph.nodes?.length));

  if (!hasFoundDraft && (!isChanged || isLoading)) return null;
  return flowID ? "changes" : "workflow";
}

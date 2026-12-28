import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { isSameCanvas } from "@/lib/dexie/draft-utils";
import {
  draftService,
  getOrCreateTempFlowId,
} from "@/services/builder-draft/draft-service";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useNodeStore } from "../stores/nodeStore";

interface Args {
  ownerId: string | null | undefined;
  flowID: string | null;
  organizationId: string | null;
}

/**
 * Stores what the canvas holds as a draft, if it differs from the last canvas
 * the server confirmed. The stores are read at once, so the canvas may be
 * emptied right after the call.
 *
 * Drafts are only ever written over here, never deleted. One goes when the
 * person discards it, when a save of exactly its content is confirmed, or when
 * it expires.
 */
export async function writeDraft({ ownerId, flowID, organizationId }: Args) {
  if (!ownerId || useAuthStore.getState().user?.id !== ownerId) return;
  const { nodes, nodeCounter } = useNodeStore.getState();
  const { edges } = useEdgeStore.getState();
  const graph = useGraphStore.getState();
  const saved = graph.savedCanvas;
  // While the workflow in the URL loads, the canvas isn't showing it.
  if (flowID && graph.loadedGraph?.id !== flowID) return;
  // An undone edit is written over the draft it made. With no draft of this
  // canvas, the one stored is older and may still be wanted.
  if (isSameCanvas(saved, { nodes, edges }) && !graph.hasDraft) return;

  const savedID = saved?.id ?? flowID;
  try {
    await draftService.saveDraft(
      savedID ?? getOrCreateTempFlowId(organizationId),
      {
        nodes,
        edges,
        graphSchemas: {
          input: graph.inputSchema,
          credentials: graph.credentialsInputSchema,
          output: graph.outputSchema,
        },
        nodeCounter,
        flowVersion: savedID
          ? (saved?.version ?? graph.loadedGraph?.version)
          : undefined,
      },
      ownerId,
    );
    graph.setHasDraft(graph);
  } catch (error) {
    console.error("[DraftPersistence] Failed to save draft:", error);
  }
}

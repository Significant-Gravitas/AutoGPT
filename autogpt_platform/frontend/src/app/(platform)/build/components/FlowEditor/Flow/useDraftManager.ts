import {
  useState,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
} from "react";
import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import {
  draftService,
  getTempFlowId,
  getOrCreateTempFlowId,
} from "@/services/builder-draft/draft-service";
import { BuilderDraft } from "@/lib/dexie/db";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import {
  calculateDraftDiff,
  DraftDiff,
  isSameCanvas,
} from "@/lib/dexie/draft-utils";
import { useNodeStore } from "../../../stores/nodeStore";
import { useEdgeStore } from "../../../stores/edgeStore";
import { useGraphStore } from "../../../stores/graphStore";
import { useHistoryStore } from "../../../stores/historyStore";
import { useBuilderTenantScope } from "../../../hooks/useBuilderTenantScope";

const AUTO_SAVE_INTERVAL_MS = 15000; // 15 seconds

interface DraftRecoveryState {
  flowId: string | null;
  draft: BuilderDraft;
  diff: DraftDiff;
  isFromEarlierVersion: boolean;
}

/**
 * Consolidated hook for draft persistence and recovery
 * - Saves unsaved changes 15 seconds after the last one
 * - Saves them at once when the builder closes, opens another workflow or version, or is hidden
 * - Checks for and manages unsaved drafts on load
 */
export function useDraftManager(isInitialLoadComplete: boolean) {
  const [recovery, setRecovery] = useState<DraftRecoveryState | null>(null);

  // Drafts are saved under, and only offered to, the signed-in account.
  const userId = useAuth().user?.id ?? null;

  const [{ flowID, flowVersion }] = useQueryStates({
    flowID: parseAsString,
    flowVersion: parseAsInteger,
  });
  const currentRecovery =
    recovery?.flowId === flowID && recovery.draft.ownerId === userId
      ? recovery
      : null;
  const draft = currentRecovery?.draft ?? null;

  const { organizationId } = useBuilderTenantScope();
  const saveTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  // The draft this canvas last wrote, to withdraw if its edits are undone.
  const writtenRef = useRef<BuilderDraft | null>(null);
  // The version a restored draft was made on, until the canvas is saved or
  // loaded again.
  const restoredRef = useRef<{
    over: ReturnType<typeof useGraphStore.getState>["savedCanvas"];
    version: number | undefined;
  } | null>(null);

  // Writes what the canvas holds and the saved workflow doesn't, under the
  // workflow and organization of the render that made this function. The stores
  // are read at once, so the canvas may be emptied right after the call.
  const saveDraft = useCallback(async () => {
    if (!userId || useAuthStore.getState().user?.id !== userId) return;
    const { nodes, nodeCounter } = useNodeStore.getState();
    const { edges } = useEdgeStore.getState();
    const graph = useGraphStore.getState();
    // While the workflow in the URL loads, the canvas isn't showing it.
    if (flowID && graph.loadedGraph?.id !== flowID) return;

    try {
      if (isSameCanvas(graph.savedCanvas, { nodes, edges })) {
        // Undone since the last write, so there is nothing left to restore.
        const written = writtenRef.current;
        writtenRef.current = null;
        if (written && (!flowID || written.id === flowID)) {
          await draftService.withdrawDraft(written);
        }
        return;
      }
      if (nodes.length === 0 && edges.length === 0) return;
      // Edits made while a save was on its way belong to what it saved.
      const savedAs = graph.savedCanvas?.savedAs;
      const restored = restoredRef.current;
      const madeOnVersion =
        restored && restored.over === graph.savedCanvas
          ? restored.version
          : (savedAs?.version ?? graph.loadedGraph?.version);
      const id = savedAs?.id ?? flowID ?? getOrCreateTempFlowId(organizationId);
      writtenRef.current = await draftService.saveDraft(
        id,
        {
          nodes,
          edges,
          graphSchemas: {
            input: graph.inputSchema,
            credentials: graph.credentialsInputSchema,
            output: graph.outputSchema,
          },
          nodeCounter,
          flowVersion: flowID || savedAs ? madeOnVersion : undefined,
        },
        userId,
      );
    } catch (error) {
      console.error("[DraftPersistence] Failed to save draft:", error);
    }
  }, [userId, flowID, organizationId]);

  useEffect(() => {
    function scheduleSave() {
      if (saveTimeoutRef.current) clearTimeout(saveTimeoutRef.current);
      saveTimeoutRef.current = setTimeout(
        () => void saveDraft(),
        AUTO_SAVE_INTERVAL_MS,
      );
    }
    const unsubscribeNodes = useNodeStore.subscribe((state, before) => {
      if (state.nodes !== before.nodes) scheduleSave();
    });
    const unsubscribeEdges = useEdgeStore.subscribe((state, before) => {
      if (state.edges !== before.edges) scheduleSave();
    });

    return () => {
      unsubscribeNodes();
      unsubscribeEdges();
      if (saveTimeoutRef.current) clearTimeout(saveTimeoutRef.current);
    };
  }, [saveDraft]);

  // Closing or reloading the tab. The browser may cut the write short, so the
  // draft is also written whenever the page is hidden.
  useEffect(() => {
    function saveNow() {
      void saveDraft();
    }
    function saveWhenHidden() {
      if (document.visibilityState === "hidden") saveNow();
    }

    window.addEventListener("beforeunload", saveNow);
    document.addEventListener("visibilitychange", saveWhenHidden);
    return () => {
      window.removeEventListener("beforeunload", saveNow);
      document.removeEventListener("visibilitychange", saveWhenHidden);
    };
  }, [saveDraft]);

  // Leaving the builder, or opening another workflow or version in it. A layout effect's
  // cleanup runs before every ordinary one, and so before useFlow empties the
  // canvas.
  useLayoutEffect(() => {
    return () => {
      void saveDraft();
      writtenRef.current = null;
    };
  }, [saveDraft, flowVersion]);

  useEffect(() => {
    draftService.cleanupExpired().catch((error) => {
      console.error(
        "[DraftPersistence] Failed to cleanup expired drafts:",
        error,
      );
    });
  }, []);

  useEffect(() => {
    const effectiveFlowId = flowID || getTempFlowId(organizationId);
    if (!isInitialLoadComplete || !effectiveFlowId || !userId) return;
    let cancelled = false;

    void loadRecovery(effectiveFlowId, userId);
    async function loadRecovery(id: string, owner: string) {
      try {
        const draft = await draftService.loadDraft(id, owner);
        if (cancelled) return;
        if (!draft) {
          setRecovery(null);
          return;
        }
        const currentNodes = useNodeStore.getState().nodes;
        const currentEdges = useEdgeStore.getState().edges;
        const isDifferent = draftService.isDraftDifferent(
          draft,
          currentNodes,
          currentEdges,
        );
        const shownVersion = useGraphStore.getState().loadedGraph?.version;
        if (isDifferent && (draft.nodes.length > 0 || draft.edges.length > 0)) {
          setRecovery({
            flowId: flowID,
            draft,
            diff: calculateDraftDiff(
              draft.nodes,
              draft.edges,
              currentNodes,
              currentEdges,
            ),
            isFromEarlierVersion:
              flowID !== null &&
              shownVersion !== undefined &&
              draft.flowVersion !== undefined &&
              draft.flowVersion < shownVersion,
          });
        } else {
          setRecovery(null);
          await draftService.deleteDraft(id);
        }
      } catch (error) {
        console.error("[DraftRecovery] Failed to check for draft:", error);
      }
    }
    return () => {
      cancelled = true;
    };
  }, [flowID, organizationId, isInitialLoadComplete, userId]);

  const loadDraft = useCallback(async () => {
    if (!draft) return;

    try {
      restoredRef.current = {
        over: useGraphStore.getState().savedCanvas,
        version: draft.flowVersion,
      };
      useNodeStore.getState().setNodes(draft.nodes);
      useEdgeStore.getState().setEdges(draft.edges);
      draft.nodes.forEach((node) => {
        useNodeStore.getState().syncHardcodedValuesWithHandleIds(node.id);
      });

      if (draft.nodeCounter !== undefined) {
        useNodeStore.setState({ nodeCounter: draft.nodeCounter });
      }

      if (draft.graphSchemas) {
        useGraphStore
          .getState()
          .setGraphSchemas(
            draft.graphSchemas.input as Record<string, unknown> | null,
            draft.graphSchemas.credentials as Record<string, unknown> | null,
            draft.graphSchemas.output as Record<string, unknown> | null,
          );
      }

      useHistoryStore.getState().initializeHistory();

      await draftService.deleteDraft(draft.id);

      setRecovery(null);
    } catch (error) {
      console.error("[DraftRecovery] Failed to load draft:", error);
    }
  }, [draft]);

  const discardDraft = useCallback(async () => {
    if (!draft) return;

    try {
      await draftService.deleteDraft(draft.id);
    } catch (error) {
      console.error("[DraftRecovery] Failed to discard draft:", error);
    }

    setRecovery(null);
  }, [draft]);

  // The draft stays stored, and is offered again the next time the workflow
  // opens, unless a new edit has replaced it by then.
  const closeRecovery = useCallback(() => setRecovery(null), []);

  return {
    // Recovery popup props
    isRecoveryOpen: currentRecovery !== null,
    savedAt: draft?.savedAt ?? 0,
    nodeCount: draft?.nodes.length ?? 0,
    edgeCount: draft?.edges.length ?? 0,
    diff: currentRecovery?.diff ?? null,
    isFromEarlierVersion: currentRecovery?.isFromEarlierVersion ?? false,
    loadDraft,
    discardDraft,
    closeRecovery,
  };
}

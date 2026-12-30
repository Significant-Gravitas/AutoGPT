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
} from "@/services/builder-draft/draft-service";
import { BuilderDraft } from "@/lib/dexie/db";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { calculateDraftDiff, DraftDiff } from "@/lib/dexie/draft-utils";
import { useNodeStore } from "../../../stores/nodeStore";
import { useEdgeStore } from "../../../stores/edgeStore";
import { useGraphStore } from "../../../stores/graphStore";
import { useHistoryStore } from "../../../stores/historyStore";
import { writeDraft } from "../../../helpers/writeDraft";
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

  // Under the workflow and organization of the render that made this function.
  const saveDraft = useCallback(
    () => writeDraft({ ownerId: userId, flowID, organizationId }),
    [userId, flowID, organizationId],
  );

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

  // Leaving the builder, or opening another workflow or version in it. A layout
  // effect's cleanup runs before every ordinary one, and so before useFlow
  // empties the canvas.
  useLayoutEffect(() => {
    return () => {
      void saveDraft();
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
    const { setHasFoundDraft } = useGraphStore.getState();
    setHasFoundDraft(false);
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
        setHasFoundDraft(isDifferent);
        if (isDifferent) {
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
        }
      } catch (error) {
        console.error("[DraftRecovery] Failed to check for draft:", error);
      }
    }
    return () => {
      cancelled = true;
    };
  }, [flowID, organizationId, isInitialLoadComplete, userId]);

  const loadDraft = useCallback(() => {
    if (!draft) return;

    try {
      const { savedCanvas, setSavedCanvas } = useGraphStore.getState();
      if (savedCanvas) {
        setSavedCanvas({ ...savedCanvas, version: draft.flowVersion });
      }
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
      useGraphStore.getState().setHasFoundDraft(false);
      setRecovery(null);
    } catch (error) {
      console.error("[DraftRecovery] Failed to load draft:", error);
    }
  }, [draft]);

  const discardDraft = useCallback(async () => {
    if (!draft) return;

    try {
      await draftService.deleteDraft(draft.id);
      useGraphStore.getState().setHasFoundDraft(false);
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

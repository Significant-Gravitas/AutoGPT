import { useState, useCallback, useEffect, useRef } from "react";
import { parseAsString, parseAsInteger, useQueryStates } from "nuqs";
import {
  draftService,
  getTempFlowId,
  getOrCreateTempFlowId,
  DraftData,
} from "@/services/builder-draft/draft-service";
import { BuilderDraft } from "@/lib/dexie/db";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import {
  cleanNodes,
  cleanEdges,
  calculateDraftDiff,
  DraftDiff,
} from "@/lib/dexie/draft-utils";
import { useNodeStore } from "../../../stores/nodeStore";
import { useEdgeStore } from "../../../stores/edgeStore";
import { useGraphStore } from "../../../stores/graphStore";
import { useHistoryStore } from "../../../stores/historyStore";
import isEqual from "lodash/isEqual";

const AUTO_SAVE_INTERVAL_MS = 15000; // 15 seconds

interface DraftRecoveryState {
  flowId: string | null;
  draft: BuilderDraft;
  diff: DraftDiff;
}

/**
 * Consolidated hook for draft persistence and recovery
 * - Auto-saves builder state every 15 seconds
 * - Saves on beforeunload event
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

  const lastSavedStateRef = useRef<DraftData | null>(null);
  const saveTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const isDirtyRef = useRef(false);

  const getEffectiveFlowId = useCallback((): string => {
    return flowID || getOrCreateTempFlowId();
  }, [flowID]);

  const getCurrentState = useCallback((): DraftData => {
    const nodes = useNodeStore.getState().nodes;
    const edges = useEdgeStore.getState().edges;
    const nodeCounter = useNodeStore.getState().nodeCounter;
    const graphStore = useGraphStore.getState();

    return {
      nodes,
      edges,
      graphSchemas: {
        input: graphStore.inputSchema,
        credentials: graphStore.credentialsInputSchema,
        output: graphStore.outputSchema,
      },
      nodeCounter,
      flowVersion: flowVersion ?? undefined,
    };
  }, [flowVersion]);

  const cleanStateForComparison = useCallback((stateData: DraftData) => {
    return {
      nodes: cleanNodes(stateData.nodes),
      edges: cleanEdges(stateData.edges),
    };
  }, []);

  const hasChanges = useCallback((): boolean => {
    const currentState = getCurrentState();

    if (!lastSavedStateRef.current) {
      return currentState.nodes.length > 0;
    }

    const currentClean = cleanStateForComparison(currentState);
    const lastClean = cleanStateForComparison(lastSavedStateRef.current);

    return !isEqual(currentClean, lastClean);
  }, [getCurrentState, cleanStateForComparison]);

  const saveDraft = useCallback(async () => {
    if (!userId || useAuthStore.getState().user?.id !== userId) return;
    const effectiveFlowId = getEffectiveFlowId();
    const currentState = getCurrentState();

    if (currentState.nodes.length === 0 && currentState.edges.length === 0) {
      return;
    }

    if (!hasChanges()) {
      return;
    }

    try {
      await draftService.saveDraft(effectiveFlowId, currentState, userId);
      lastSavedStateRef.current = currentState;
      isDirtyRef.current = false;
    } catch (error) {
      console.error("[DraftPersistence] Failed to save draft:", error);
    }
  }, [userId, getEffectiveFlowId, getCurrentState, hasChanges]);

  const scheduleSave = useCallback(() => {
    isDirtyRef.current = true;

    if (saveTimeoutRef.current) {
      clearTimeout(saveTimeoutRef.current);
    }

    saveTimeoutRef.current = setTimeout(() => {
      saveDraft();
    }, AUTO_SAVE_INTERVAL_MS);
  }, [saveDraft]);

  useEffect(() => {
    const unsubscribeNodes = useNodeStore.subscribe((storeState, prevState) => {
      if (storeState.nodes !== prevState.nodes) {
        scheduleSave();
      }
    });

    const unsubscribeEdges = useEdgeStore.subscribe((storeState, prevState) => {
      if (storeState.edges !== prevState.edges) {
        scheduleSave();
      }
    });

    return () => {
      unsubscribeNodes();
      unsubscribeEdges();
    };
  }, [scheduleSave]);

  useEffect(() => {
    const handleBeforeUnload = () => {
      if (
        isDirtyRef.current &&
        userId &&
        useAuthStore.getState().user?.id === userId
      ) {
        const effectiveFlowId = getEffectiveFlowId();
        const currentState = getCurrentState();

        if (
          currentState.nodes.length === 0 &&
          currentState.edges.length === 0
        ) {
          return;
        }

        draftService
          .saveDraft(effectiveFlowId, currentState, userId)
          .catch(() => {
            // Ignore errors on unload
          });
      }
    };

    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => {
      window.removeEventListener("beforeunload", handleBeforeUnload);
    };
  }, [userId, getEffectiveFlowId, getCurrentState]);

  useEffect(() => {
    return () => {
      if (saveTimeoutRef.current) {
        clearTimeout(saveTimeoutRef.current);
      }
      if (isDirtyRef.current) {
        saveDraft();
      }
    };
  }, [saveDraft]);

  useEffect(() => {
    draftService.cleanupExpired().catch((error) => {
      console.error(
        "[DraftPersistence] Failed to cleanup expired drafts:",
        error,
      );
    });
  }, []);

  useEffect(() => {
    const effectiveFlowId = flowID || getTempFlowId();
    if (!isInitialLoadComplete || !effectiveFlowId || !userId) return;
    let cancelled = false;

    void loadRecovery(effectiveFlowId, userId);
    async function loadRecovery(id: string, owner: string) {
      try {
        const draft = await draftService.loadDraft(id, owner);
        if (cancelled || !draft) return;
        const currentNodes = useNodeStore.getState().nodes;
        const currentEdges = useEdgeStore.getState().edges;
        const isDifferent = draftService.isDraftDifferent(
          draft,
          currentNodes,
          currentEdges,
        );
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
          });
        } else {
          await draftService.deleteDraft(id);
        }
      } catch (error) {
        console.error("[DraftRecovery] Failed to check for draft:", error);
      }
    }
    return () => {
      cancelled = true;
    };
  }, [flowID, isInitialLoadComplete, userId]);

  const loadDraft = useCallback(async () => {
    if (!draft) return;

    try {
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

  return {
    // Recovery popup props
    isRecoveryOpen: currentRecovery !== null,
    savedAt: draft?.savedAt ?? 0,
    nodeCount: draft?.nodes.length ?? 0,
    edgeCount: draft?.edges.length ?? 0,
    diff: currentRecovery?.diff ?? null,
    loadDraft,
    discardDraft,
  };
}

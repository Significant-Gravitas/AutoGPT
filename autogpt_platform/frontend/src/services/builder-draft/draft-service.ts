import {
  db,
  BuilderDraft,
  DRAFT_EXPIRY_MS,
  cleanupExpiredDrafts,
  deleteDraftIf,
} from "../../lib/dexie/db";
import type { CustomNode } from "@/app/(platform)/build/components/FlowEditor/nodes/CustomNode/CustomNode";
import type { CustomEdge } from "@/app/(platform)/build/components/FlowEditor/edges/CustomEdge";
import {
  cleanNodes,
  cleanEdges,
  isSameCanvas,
} from "../../lib/dexie/draft-utils";
import isEqual from "lodash/isEqual";
import { environment } from "@/services/environment";
import {
  BUILDER_TEMP_FLOW_ID_KEY,
  isDraftOwner,
} from "@/services/account-drafts/account-drafts";
import { v4 as uuidv4 } from "uuid";

// Each organization has an unsaved workflow of its own.
function tempFlowKey(organizationId: string | null) {
  return organizationId
    ? `${BUILDER_TEMP_FLOW_ID_KEY}:${organizationId}`
    : BUILDER_TEMP_FLOW_ID_KEY;
}

// The key without an organization, used before one is known and by older
// builds, is taken over once, by the first organization that reads it.
function readTempFlowId(organizationId: string | null) {
  const key = tempFlowKey(organizationId);
  const own = sessionStorage.getItem(key);
  if (own || !organizationId) return own;
  const shared = sessionStorage.getItem(BUILDER_TEMP_FLOW_ID_KEY);
  if (shared) {
    sessionStorage.setItem(key, shared);
    sessionStorage.removeItem(BUILDER_TEMP_FLOW_ID_KEY);
  }
  return shared;
}

export function getOrCreateTempFlowId(
  organizationId: string | null = null,
): string {
  if (environment.isServerSide()) {
    return `temp_${uuidv4({})}`;
  }

  let tempId = readTempFlowId(organizationId);
  if (!tempId) {
    tempId = `temp_${uuidv4({})}`;
    sessionStorage.setItem(tempFlowKey(organizationId), tempId);
  }
  return tempId;
}

export function clearTempFlowId(organizationId: string | null = null): void {
  if (environment.isClientSide()) {
    sessionStorage.removeItem(tempFlowKey(organizationId));
  }
}

export function getTempFlowId(
  organizationId: string | null = null,
): string | null {
  if (environment.isServerSide()) {
    return null;
  }
  return readTempFlowId(organizationId);
}

export interface DraftData {
  nodes: CustomNode[];
  edges: CustomEdge[];
  graphSchemas: {
    input: Record<string, unknown> | null;
    credentials: Record<string, unknown> | null;
    output: Record<string, unknown> | null;
  };
  nodeCounter: number;
  flowVersion?: number;
}

export const draftService = {
  async saveDraft(
    flowId: string,
    data: DraftData,
    ownerId: string,
  ): Promise<void> {
    const draft: BuilderDraft = {
      id: flowId,
      ownerId,
      nodes: data.nodes,
      edges: data.edges,
      graphSchemas: data.graphSchemas,
      nodeCounter: data.nodeCounter,
      savedAt: Date.now(),
      flowVersion: data.flowVersion,
    };

    await db.drafts.put(draft);
  },

  // Another account's draft, or one saved before drafts recorded their
  // owner, is discarded rather than offered.
  async loadDraft(
    flowId: string,
    ownerId: string,
  ): Promise<BuilderDraft | null> {
    const draft = await db.drafts.get(flowId);

    if (!draft) {
      return null;
    }
    if (!isDraftOwner(draft.ownerId, ownerId)) {
      await this.deleteDraft(flowId);
      return null;
    }
    const age = Date.now() - draft.savedAt;
    if (age > DRAFT_EXPIRY_MS) {
      await this.deleteDraft(flowId);
      return null;
    }

    return draft;
  },

  async deleteDraft(flowId: string): Promise<void> {
    await db.drafts.delete(flowId);
  },

  /** After a save: deletes the draft if it is what was saved. Answers whether
   *  it was. */
  async deleteSavedDraft(
    flowId: string,
    saved: { nodes: CustomNode[]; edges: CustomEdge[] },
  ): Promise<boolean> {
    try {
      const deleted = await deleteDraftIf(flowId, (draft) =>
        isSameCanvas(saved, draft),
      );
      return deleted > 0;
    } catch (error) {
      // The save went through all the same.
      console.error("[DraftPersistence] Failed to delete draft:", error);
      return false;
    }
  },

  async hasDraft(flowId: string): Promise<boolean> {
    const draft = await db.drafts.get(flowId);
    if (!draft) return false;

    // Check expiry
    const age = Date.now() - draft.savedAt;
    if (age > DRAFT_EXPIRY_MS) {
      await this.deleteDraft(flowId);
      return false;
    }

    return true;
  },

  isDraftDifferent(
    draft: BuilderDraft,
    currentNodes: CustomNode[],
    currentEdges: CustomEdge[],
  ): boolean {
    const draftNodesClean = cleanNodes(draft.nodes);
    const currentNodesClean = cleanNodes(currentNodes);
    const draftEdgesClean = cleanEdges(draft.edges);
    const currentEdgesClean = cleanEdges(currentEdges);

    const nodesDifferent = !isEqual(draftNodesClean, currentNodesClean);
    const edgesDifferent = !isEqual(draftEdgesClean, currentEdgesClean);

    return nodesDifferent || edgesDifferent;
  },

  cleanupExpired: cleanupExpiredDrafts,
};

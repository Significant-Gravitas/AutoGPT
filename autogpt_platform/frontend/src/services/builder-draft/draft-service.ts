import {
  db,
  BuilderDraft,
  DRAFT_EXPIRY_MS,
  cleanupExpiredDrafts,
} from "../../lib/dexie/db";
import type { CustomNode } from "@/app/(platform)/build/components/FlowEditor/nodes/CustomNode/CustomNode";
import type { CustomEdge } from "@/app/(platform)/build/components/FlowEditor/edges/CustomEdge";
import { cleanNodes, cleanEdges } from "../../lib/dexie/draft-utils";
import isEqual from "lodash/isEqual";
import { environment } from "@/services/environment";
import {
  BUILDER_TEMP_FLOW_ID_KEY,
  isDraftOwner,
} from "@/services/account-drafts/account-drafts";
import { v4 as uuidv4 } from "uuid";

export function getOrCreateTempFlowId(): string {
  if (environment.isServerSide()) {
    return `temp_${uuidv4({})}`;
  }

  let tempId = sessionStorage.getItem(BUILDER_TEMP_FLOW_ID_KEY);
  if (!tempId) {
    tempId = `temp_${uuidv4({})}`;
    sessionStorage.setItem(BUILDER_TEMP_FLOW_ID_KEY, tempId);
  }
  return tempId;
}

export function clearTempFlowId(): void {
  if (environment.isClientSide()) {
    sessionStorage.removeItem(BUILDER_TEMP_FLOW_ID_KEY);
  }
}

export function getTempFlowId(): string | null {
  if (environment.isServerSide()) {
    return null;
  }
  return sessionStorage.getItem(BUILDER_TEMP_FLOW_ID_KEY);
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

// Creating this hook, because we are using same saving stuff at multiple places in our builder

import { useCallback, useRef, useState } from "react";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import {
  usePostV1CreateNewGraph,
  usePutV1UpdateGraphVersion,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import { GraphModel } from "@/app/api/__generated__/models/graphModel";
import { Graph } from "@/app/api/__generated__/models/graph";
import { UpdateGraphResponse } from "@/app/api/__generated__/models/updateGraphResponse";
import { notifySkippedWebhookPresets } from "../helpers/skippedWebhookPresets";
import { useNodeStore } from "../stores/nodeStore";
import { useEdgeStore } from "../stores/edgeStore";
import { graphsEquivalent } from "../components/NewControlPanel/NewSaveControl/helpers";
import { useGraphStore } from "../stores/graphStore";
import { useShallow } from "zustand/react/shallow";
import {
  draftService,
  clearTempFlowId,
  getTempFlowId,
} from "@/services/builder-draft/draft-service";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { getDoneMessage } from "@/components/contextual/TeamPicker/teamActions";
import { getWorkPlace } from "@/components/contextual/TeamPicker/workPlace";
import { getNewWorkflowParams } from "@/services/org-team/builder";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { CustomEdge } from "../components/FlowEditor/edges/CustomEdge";
import type { CustomNode } from "../components/FlowEditor/nodes/CustomNode/CustomNode";
import { writeDraft } from "../helpers/writeDraft";
import { useBuilderTenantScope } from "./useBuilderTenantScope";
import {
  describeSaveError,
  markInvalidFields,
} from "../helpers/saveGraphError";
import {
  getLoadedGraph,
  isSaveCancelled,
  waitForLoadedGraph,
} from "../helpers/waitForLoadedGraph";

interface SentCanvas {
  nodes: CustomNode[];
  edges: CustomEdge[];
  loadSignal: AbortSignal;
}

export type SaveGraphOptions = {
  showToast?: boolean;
  onSuccess?: (graph: GraphModel) => void;
  onError?: (error: any) => void;
  // Team to own a newly created agent (org-home when null). Only applied on
  // the create-new path — updating an existing graph never re-parents it.
  teamId?: string | null;
};

/** Needs useFlow mounted, which fills the loadedGraph that saves wait for. */
export const useSaveGraph = ({
  showToast = true,
  onSuccess,
  onError,
  teamId = null,
}: SaveGraphOptions) => {
  const { toast } = useToast();
  const tenantScope = useBuilderTenantScope();

  const [{ flowID, flowVersion }, setQueryStates] = useQueryStates({
    flowID: parseAsString,
    flowVersion: parseAsInteger,
    organizationId: parseAsString,
    teamId: parseAsString,
  });

  const setGraphSchemas = useGraphStore(
    useShallow((state) => state.setGraphSchemas),
  );

  // Saves waiting while the canvas is still loading the workflow they'd save.
  const [canvasWaits, setCanvasWaits] = useState(0);

  // The canvas each save sent, by what the save was called with: one save can
  // start while another is on its way.
  const sentCanvases = useRef(new WeakMap<object, SentCanvas>());

  // Also stores it as the draft, so the draft is exactly what is being saved.
  function rememberSent<Request extends object>(request: Request) {
    void writeDraft({
      ownerId: useAuthStore.getState().user?.id,
      flowID,
      organizationId: tenantScope.organizationId,
    });
    sentCanvases.current.set(request, {
      nodes: useNodeStore.getState().nodes,
      edges: useEdgeStore.getState().edges,
      loadSignal: useGraphStore.getState().loadSignal,
    });
    return request;
  }

  // Unless the builder has moved on, what was sent is now the saved canvas.
  function takeSent(request: object, { id, version }: GraphModel) {
    const sent = sentCanvases.current.get(request);
    if (!sent) return null;
    const { loadSignal, ...canvas } = sent;
    if (!loadSignal.aborted) {
      useGraphStore.getState().setSavedCanvas({ ...canvas, id, version });
    }
    return canvas;
  }

  const { mutateAsync: createNewGraph, isPending: isCreating } =
    usePostV1CreateNewGraph({
      request: getTenantRequestInit(tenantScope.organizationId, teamId),
      mutation: {
        onSuccess: async (response, request) => {
          const data = response.data as GraphModel;
          const sent = takeSent(request, data);
          setQueryStates(getNewWorkflowParams(data));

          const tempFlowId = getTempFlowId(tenantScope.organizationId);
          if (
            tempFlowId &&
            sent &&
            (await draftService.deleteSavedDraft(tempFlowId, sent))
          ) {
            clearTempFlowId(tenantScope.organizationId);
          }

          onSuccess?.(data);
          if (showToast) {
            // One person's workflow, though kept in a team, isn't the team's.
            const isShared = data.owner_type && data.owner_type !== "USER";
            const place = isShared ? getWorkPlace(data) : null;
            toast(
              place
                ? { title: getDoneMessage("Saved", place) }
                : {
                    title: "Workflow saved successfully",
                    description: "The workflow has been saved successfully.",
                    variant: "default",
                  },
            );
          }
        },
      },
    });

  const { mutateAsync: updateGraph, isPending: isUpdating } =
    usePutV1UpdateGraphVersion({
      mutation: {
        onSuccess: async (response, request) => {
          const { graphId } = request;
          const data = (response.data as UpdateGraphResponse).graph;
          const sent = takeSent(request, data);
          setQueryStates({
            flowID: data.id,
            flowVersion: data.version,
          });

          // A save can answer with a copy under a new ID; the draft sits under the one sent.
          for (const id of new Set([graphId, data.id])) {
            if (id && sent) await draftService.deleteSavedDraft(id, sent);
          }

          onSuccess?.(data);
          if (showToast) {
            toast({
              title: "Workflow saved successfully",
              description: "The workflow has been saved successfully.",
              variant: "default",
            });
          }
        },
      },
      request: getTenantRequestInit(
        tenantScope.organizationId,
        tenantScope.teamId,
      ),
    });

  const persistGraph = useCallback(
    async (values?: { name?: string; description?: string }) => {
      // A saved workflow is saved as a new version of the graph the canvas
      // shows, so while the canvas is still loading the one in the URL (just
      // after a save, or as the page opens) the save waits for it.
      let graph = flowID ? getLoadedGraph(flowID, flowVersion) : null;
      if (flowID && !graph) {
        setCanvasWaits((count) => count + 1);
        try {
          graph = await waitForLoadedGraph(flowID, flowVersion);
        } finally {
          setCanvasWaits((count) => count - 1);
        }
      }
      const graphNodes = useNodeStore.getState().getBackendNodes();
      const graphLinks = useEdgeStore.getState().getBackendLinks();

      if (graph && graph.id) {
        const data: Graph = {
          id: graph.id,
          name:
            values?.name ||
            graph.name ||
            `New Workflow ${new Date().toISOString()}`,
          description: values?.description ?? graph.description ?? "",
          nodes: graphNodes,
          links: graphLinks,
        };

        if (graphsEquivalent(graph, data)) {
          if (showToast) {
            toast({
              title: "No changes to save",
              description: "The workflow is the same as the saved version.",
              variant: "default",
            });
          }
          return graph;
        }

        const response = await updateGraph(
          rememberSent({ graphId: graph.id, data }),
        );
        const result = response.data as UpdateGraphResponse;
        const graphData = result.graph;
        setGraphSchemas(
          graphData.input_schema,
          graphData.credentials_input_schema,
          graphData.output_schema,
        );
        notifySkippedWebhookPresets(toast, result.skipped_webhook_presets);
        return graphData;
      } else {
        const data: Graph = {
          name: values?.name || `New Workflow ${new Date().toISOString()}`,
          description: values?.description || "",
          nodes: graphNodes,
          links: graphLinks,
        };

        const response = await createNewGraph(
          rememberSent({
            data: { graph: data, source: "builder" as const },
          }),
        );
        const graphData = response.data as GraphModel;
        setGraphSchemas(
          graphData.input_schema,
          graphData.credentials_input_schema,
          graphData.output_schema,
        );
        return graphData;
      }
    },
    [
      flowID,
      flowVersion,
      showToast,
      toast,
      createNewGraph,
      updateGraph,
      setGraphSchemas,
    ],
  );

  // Resolves to null when the save fails, and the user has been told why, or
  // when the builder left the workflow before it loaded.
  const saveGraph = useCallback(
    async (values?: { name?: string; description?: string }) => {
      let saved: GraphModel;
      try {
        saved = await persistGraph(values);
      } catch (error) {
        if (isSaveCancelled(error)) return null;
        onError?.(error);
        markInvalidFields(error);
        toast(describeSaveError(error));
        return null;
      }
      useNodeStore.getState().clearAllNodeErrors();
      return saved;
    },
    [persistGraph, onError, toast],
  );

  return {
    saveGraph,
    isSaving: canvasWaits > 0 || isCreating || isUpdating,
  };
};

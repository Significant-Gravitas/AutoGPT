import {
  usePostV1ExecuteGraphAgent,
  usePostV1StopGraphExecution,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import { useToast } from "@/components/molecules/Toast/use-toast";
import {
  parseAsBoolean,
  parseAsInteger,
  parseAsString,
  useQueryStates,
} from "nuqs";
import { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import { useGraphStore } from "@/app/(platform)/build/stores/graphStore";
import { useShallow } from "zustand/react/shallow";
import { useEffect, useState } from "react";
import {
  getLoadedGraph,
  isSaveCancelled,
  showsSavedGraph,
  waitForLoadedGraph,
} from "@/app/(platform)/build/helpers/waitForLoadedGraph";
import { useSaveGraph } from "@/app/(platform)/build/hooks/useSaveGraph";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import { ApiError } from "@/lib/autogpt-server-api/helpers"; // Check if this exists
import { useTutorialStore } from "@/app/(platform)/build/stores/tutorialStore";
import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

export const useRunGraph = ({
  isShared = false,
  isSettled = true,
  isBlocked = false,
}: { isShared?: boolean; isSettled?: boolean; isBlocked?: boolean } = {}) => {
  const tenantScope = useBuilderTenantScope();
  const { saveGraph, isSaving } = useSaveGraph({
    showToast: false,
  });
  const { toast } = useToast();
  const hasInputs = useGraphStore(useShallow((state) => state.hasInputs));
  const hasCredentials = useGraphStore(
    useShallow((state) => state.hasCredentials),
  );
  const setIsGraphRunning = useGraphStore(
    useShallow((state) => state.setIsGraphRunning),
  );
  const [waitingForGraph, setWaitingForGraph] = useState(false);
  const [openRunInputDialog, setOpenRunInputDialog] = useState(false);
  const [runTarget, setRunTarget] = useState<{
    graphID: string;
    graphVersion: number | null;
  } | null>(null);

  const setNodeErrorsForBackendId = useNodeStore(
    useShallow((state) => state.setNodeErrorsForBackendId),
  );
  const clearAllNodeErrors = useNodeStore(
    useShallow((state) => state.clearAllNodeErrors),
  );
  const cleanNodesStatuses = useNodeStore(
    useShallow((state) => state.cleanNodesStatuses),
  );
  const clearAllNodeExecutionResults = useNodeStore(
    useShallow((state) => state.clearAllNodeExecutionResults),
  );

  // Tutorial integration - force open dialog when tutorial requests it
  const forceOpenRunInputDialog = useTutorialStore(
    (state) => state.forceOpenRunInputDialog,
  );
  const setForceOpenRunInputDialog = useTutorialStore(
    (state) => state.setForceOpenRunInputDialog,
  );

  // Sync tutorial state with dialog state
  useEffect(() => {
    if (forceOpenRunInputDialog && !openRunInputDialog) {
      setOpenRunInputDialog(true);
    }
  }, [forceOpenRunInputDialog, openRunInputDialog]);

  // Reset tutorial state when dialog closes
  const handleSetOpenRunInputDialog = (isOpen: boolean) => {
    setOpenRunInputDialog(isOpen);
    if (!isOpen && forceOpenRunInputDialog) {
      setForceOpenRunInputDialog(false);
    }
  };

  const [{ flowID, flowVersion, flowExecutionID, run }, setQueryStates] =
    useQueryStates({
      flowID: parseAsString,
      flowVersion: parseAsInteger,
      flowExecutionID: parseAsString,
      run: parseAsBoolean,
    });
  const loadedGraph = useGraphStore((state) => state.loadedGraph);

  // A link made with `opensRunDialog`: opens the dialog once the workflow
  // shows, and never runs it, which is the person's own press. The link counts
  // once: a workflow that can't run then doesn't open the dialog later.
  useEffect(() => {
    if (!run || !flowID || !isSettled) return;
    const graph = getLoadedGraph(flowID, flowVersion);
    if (!graph) return;
    void setQueryStates({ run: null });
    if (isBlocked) return;
    setRunTarget({ graphID: flowID, graphVersion: graph.version ?? null });
    setOpenRunInputDialog(true);
  }, [
    run,
    flowID,
    flowVersion,
    loadedGraph,
    isSettled,
    isBlocked,
    setQueryStates,
  ]);

  const { mutateAsync: executeGraph, isPending: isExecutingGraph } =
    usePostV1ExecuteGraphAgent({
      mutation: {
        onSuccess: (response) => {
          clearAllNodeErrors();
          const { id } = response.data as GraphExecutionMeta;
          setQueryStates({
            flowExecutionID: id,
          });
        },
        onError: (error: any) => {
          setIsGraphRunning(false);
          if (error instanceof ApiError && error.isGraphValidationError?.()) {
            const errorData = error.response?.detail;

            if (errorData?.node_errors) {
              Object.entries(errorData.node_errors).forEach(
                ([backendId, nodeErrors]) => {
                  setNodeErrorsForBackendId(
                    backendId,
                    nodeErrors as { [key: string]: string },
                  );
                },
              );

              useNodeStore.getState().nodes.forEach((node) => {
                const backendId = node.data.metadata?.backend_id || node.id;
                if (!errorData.node_errors[backendId as string]) {
                  useNodeStore.getState().updateNodeErrors(node.id, {});
                }
              });
            }

            toast({
              title: errorData?.message || "Workflow validation failed",
              description:
                "Please fix the validation errors on the highlighted nodes and try again.",
              variant: "destructive",
            });
          } else {
            toast({
              title:
                (error.detail as string) ?? "An unexpected error occurred.",
              description: "An unexpected error occurred.",
              variant: "destructive",
            });
          }
        },
      },
      request: getTenantRequestInit(
        tenantScope.organizationId,
        tenantScope.teamId,
        tenantScope.isReady,
      ),
    });

  const { mutateAsync: stopGraph, isPending: isTerminatingGraph } =
    usePostV1StopGraphExecution({
      mutation: {
        onSuccess: () => {},
        onError: (error: any) => {
          toast({
            title: (error.detail as string) ?? "An unexpected error occurred.",
            description: "An unexpected error occurred.",
            variant: "destructive",
          });
        },
      },
      request: getTenantRequestInit(
        tenantScope.organizationId,
        tenantScope.teamId,
        tenantScope.isReady,
      ),
    });

  const handleRunGraph = async ({
    dryRun = false,
  }: { dryRun?: boolean } = {}) => {
    // Use the version returned by the save, not the one captured in this
    // closure — saving creates a new graph version and the stale closure value
    // would run the previous (pre-edit) version. See the delete-node-then-run bug.
    // A shared workflow isn't theirs to save: the version on the canvas runs.
    const savedGraph =
      isShared && flowID
        ? getLoadedGraph(flowID, flowVersion)
        : await saveGraph(undefined);
    if (!savedGraph) return;

    if (!dryRun && (hasInputs() || hasCredentials())) {
      // Sub-workflow keys come from the loaded graph. The URL update
      // after saving can still be loading those steps when Run is clicked.
      if (
        savedGraph.id &&
        savedGraph.version != null &&
        !showsSavedGraph(savedGraph)
      ) {
        setWaitingForGraph(true);
        try {
          await waitForLoadedGraph(savedGraph.id, savedGraph.version);
        } catch (error) {
          if (!isSaveCancelled(error)) {
            toast({
              title: "Could not load the saved workflow",
              description:
                error instanceof Error ? error.message : "Try again.",
              variant: "destructive",
            });
          }
          return;
        } finally {
          setWaitingForGraph(false);
        }
      }
      // Hand the freshly-saved version to the dialog so it runs THIS version,
      // not the stale one still in the URL (setQueryStates updates it async).
      setRunTarget({
        graphID: savedGraph?.id ?? flowID ?? "",
        graphVersion: savedGraph?.version ?? flowVersion ?? null,
      });
      setOpenRunInputDialog(true);
    } else {
      // Clear stale results so the UI shows fresh output from this execution
      clearAllNodeExecutionResults();
      cleanNodesStatuses();
      // Optimistically set running state immediately for responsive UI
      setIsGraphRunning(true);
      await executeGraph({
        graphId: savedGraph?.id ?? flowID ?? "",
        graphVersion: savedGraph?.version ?? flowVersion ?? null,
        data: {
          inputs: {},
          credentials_inputs: {},
          source: "builder",
          ...(dryRun && { dry_run: true }),
        },
      });
    }
  };

  const handleStopGraph = async () => {
    if (!flowExecutionID) {
      return;
    }
    await stopGraph({
      graphId: flowID ?? "",
      graphExecId: flowExecutionID,
    });
  };

  return {
    handleRunGraph,
    handleStopGraph,
    isSaving: isSaving || waitingForGraph,
    isExecutingGraph,
    isTerminatingGraph,
    openRunInputDialog,
    setOpenRunInputDialog: handleSetOpenRunInputDialog,
    runTarget,
  };
};

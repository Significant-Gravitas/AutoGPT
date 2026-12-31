import { useGraphStore } from "@/app/(platform)/build/stores/graphStore";
import { usePostV1ExecuteGraphAgent } from "@/app/api/__generated__/endpoints/graphs/graphs";

import {
  ApiError,
  CredentialsMetaInput,
  GraphExecutionMeta,
} from "@/lib/autogpt-server-api";
import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import { useMemo, useState } from "react";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useReactFlow } from "@xyflow/react";
import type { CredentialField } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/helpers";
import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import type { ProviderChoices } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/CredentialsGroupedView";
import { useRunCredentials } from "./useRunCredentials";

export const useRunInputDialog = ({
  isOpen = true,
  setIsOpen,
  graphID,
  graphVersion,
  purpose = "run",
  providerChoices,
}: {
  isOpen?: boolean;
  setIsOpen: (isOpen: boolean) => void;
  graphID?: string;
  graphVersion?: number | null;
  purpose?: "run" | "schedule";
  /** Providers picked in the run form, which clears the field's key. */
  providerChoices?: ProviderChoices;
}) => {
  const tenantScope = useBuilderTenantScope();
  const credentialsSchema = useGraphStore(
    (state) => state.credentialsInputSchema,
  );
  const setIsGraphRunning = useGraphStore((state) => state.setIsGraphRunning);
  // A run starts on the keys picked on the steps, not the platform's. A
  // schedule runs while no one watches, and one for an expert's workflow can
  // only use the keys the expert was granted, so it starts on the platform's
  // key, which needs none.
  const {
    nodeCredentials,
    stepKeyStates,
    restoreStepKeys,
    credentialValues,
    clearedFields,
    handleCredentialFieldChange,
    handleAutoSelectCredential,
    replaceCredentialValues,
  } = useRunCredentials({ startsOnStepKeys: isOpen && purpose === "run" });

  const [openCronSchedulerDialog, setOpenCronSchedulerDialog] = useState(false);
  const [inputValues, setInputValues] = useState<Record<string, any>>({});
  const [{ flowID, flowVersion }, setQueryStates] = useQueryStates({
    flowExecutionID: parseAsString,
    flowID: parseAsString,
    flowVersion: parseAsInteger,
  });
  const { toast } = useToast();
  const { setViewport } = useReactFlow();

  const { mutateAsync: executeGraph, isPending: isExecutingGraph } =
    usePostV1ExecuteGraphAgent({
      mutation: {
        onSuccess: (response) => {
          const { id } = response.data as GraphExecutionMeta;
          setQueryStates({
            flowExecutionID: id,
          });
        },
        onError: (error) => {
          if (error instanceof ApiError && error.isGraphValidationError()) {
            const errorData = error.response?.detail || {
              node_errors: {},
              message: undefined,
            };
            const nodeErrors = errorData.node_errors || {};

            if (Object.keys(nodeErrors).length > 0) {
              Object.entries(nodeErrors).forEach(
                ([nodeId, nodeErrorsForNode]) => {
                  useNodeStore
                    .getState()
                    .updateNodeErrors(
                      nodeId,
                      nodeErrorsForNode as { [key: string]: string },
                    );
                },
              );
            } else {
              useNodeStore.getState().nodes.forEach((node) => {
                useNodeStore.getState().updateNodeErrors(node.id, {});
              });
            }

            toast({
              title: errorData?.message || "Workflow validation failed",
              description:
                "Please fix the validation errors on the highlighted nodes and try again.",
              variant: "destructive",
            });
            setIsOpen(false);

            const firstBackendId = Object.keys(nodeErrors)[0];

            if (firstBackendId) {
              const firstErrorNode = useNodeStore
                .getState()
                .nodes.find(
                  (n) =>
                    n.data.metadata?.backend_id === firstBackendId ||
                    n.id === firstBackendId,
                );

              if (firstErrorNode) {
                setTimeout(() => {
                  setViewport(
                    {
                      x:
                        -firstErrorNode.position.x * 0.8 +
                        window.innerWidth / 2 -
                        150,
                      y: -firstErrorNode.position.y * 0.8 + 50,
                      zoom: 0.8,
                    },
                    { duration: 500 },
                  );
                }, 50);
              }
            }
          } else {
            toast({
              title: "Error running workflow",
              description:
                (error as Error).message || "An unexpected error occurred.",
              variant: "destructive",
            });
            setIsOpen(false);
          }
          setIsGraphRunning(false);
        },
      },
      request: getTenantRequestInit(
        tenantScope.organizationId,
        tenantScope.teamId,
        tenantScope.isReady,
      ),
    });

  // Convert credentials schema to credential fields array for CredentialsGroupedView
  const credentialFields: CredentialField[] = useMemo(() => {
    if (!credentialsSchema?.properties) return [];
    return Object.entries(credentialsSchema.properties);
  }, [credentialsSchema]);

  // Get required credentials as a Set
  const requiredCredentials = useMemo(() => {
    return new Set<string>(credentialsSchema?.required || []);
  }, [credentialsSchema]);

  const canRun = credentialFields.every(([key, field]) => {
    const selected = credentialValues[key];
    if (!requiredCredentials.has(key)) {
      // A provider picked on an optional field with no key of it yet would
      // run without the field. Untouched fields and a picked None still run.
      const choice = providerChoices?.[key];
      return (
        !choice?.autoSelect ||
        (!!selected?.id && selected.provider === choice.name)
      );
    }
    if (stepKeyStates.get(key) === "per-step") return true;
    return (
      !!selected?.id &&
      (!field.credentials_provider?.length ||
        field.credentials_provider.includes(selected.provider))
    );
  });

  const handleManualRun = async () => {
    if (!canRun) return;
    // Filter out incomplete credentials (those without a valid id)
    // RJSF auto-populates const values (provider, type) but not id field
    const validCredentials = Object.fromEntries(
      Object.entries(credentialValues).filter(([_, cred]) => cred && cred.id),
    );

    useNodeStore.getState().clearAllNodeExecutionResults();
    useNodeStore.getState().cleanNodesStatuses();

    await executeGraph({
      // Prefer the freshly-saved version handed in by the caller; the URL's
      // flowVersion is updated asynchronously and may still be stale here.
      graphId: graphID ?? flowID ?? "",
      graphVersion: graphVersion ?? flowVersion ?? null,
      data: {
        inputs: inputValues,
        credentials_inputs: validCredentials,
        source: "builder",
      },
    });
    // Optimistically set running state immediately for responsive UI
    setIsGraphRunning(true);
    setIsOpen(false);
  };

  const handleInputChange = (inputValues: Record<string, any>) => {
    setInputValues(inputValues);
  };
  const handleCredentialChange = (
    credentialValues: Record<string, CredentialsMetaInput>,
  ) => {
    replaceCredentialValues(credentialValues);
  };

  return {
    credentialFields,
    requiredCredentials,
    nodeCredentials,
    stepKeyStates,
    restoreStepKeys,
    clearedFields,
    inputValues,
    credentialValues,
    canRun,
    isExecutingGraph,
    handleInputChange,
    handleCredentialChange,
    handleCredentialFieldChange,
    handleAutoSelectCredential,
    handleManualRun,
    openCronSchedulerDialog,
    setOpenCronSchedulerDialog,
  };
};

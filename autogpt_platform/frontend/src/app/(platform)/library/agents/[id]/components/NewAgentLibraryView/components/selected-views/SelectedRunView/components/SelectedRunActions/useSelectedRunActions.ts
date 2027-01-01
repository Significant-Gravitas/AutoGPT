"use client";

import {
  getGetV1ListGraphExecutionsQueryKey,
  usePostV1ExecuteGraphAgent,
  usePostV1StopGraphExecution,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import {
  getGetV2ListPresetsQueryKey,
  usePostV2CreateANewPreset,
} from "@/app/api/__generated__/endpoints/presets/presets";
import type { GraphExecution } from "@/app/api/__generated__/models/graphExecution";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import {
  getTenantRequestInit,
  getTeamScopedQueryKey,
} from "@/components/contextual/TeamPicker/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { getBuilderHref } from "@/services/org-team/builder";
import {
  CredentialsActionsContext,
  CredentialsProvidersContext,
} from "@/providers/agent-credentials/credentials-provider";
import { useRunPlace } from "@/components/contextual/CredentialsInput/run-place/RunPlaceProvider";
import { useContext, useEffect, useRef, useState } from "react";
import { formatValidationError } from "../../../../modals/RunAgentModal/errorHelpers";
import {
  checkDeletedKeys,
  getDeletedKeys,
  getSavedKeys,
  readSavedKeys,
} from "../../../shared/deleted-keys";
import { useVersionAgent } from "../../../shared/useVersionAgent";
import {
  describeDeletedKeys,
  getRefusedKeys,
  getRerunForm,
  RerunForm,
  refusesRunKeys,
} from "./helpers";

interface Params {
  agentGraphId: string;
  run?: GraphExecution;
  agent?: LibraryAgent;
  onSelectRun?: (id: string) => void;
}

export function useSelectedRunActions({
  agentGraphId,
  run,
  agent,
  onSelectRun,
}: Params) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const allProviders = useContext(CredentialsProvidersContext);
  const credentialsActions = useContext(CredentialsActionsContext);
  const place = useRunPlace();
  // The saved keys as they are now: a refusal can come back after they loaded,
  // to a Rerun pressed while they were still loading
  const latestProviders = useRef(allProviders);
  useEffect(() => {
    latestProviders.current = allProviders;
  });

  const [showDeleteDialog, setShowDeleteDialog] = useState(false);
  // The run Create Template was opened for
  const [templateRunId, setTemplateRunId] = useState<string | null>(null);
  // The run form a rerun opens to replace the run's deleted keys
  const [rerunForm, setRerunForm] = useState<RerunForm | null>(null);
  // The user's keys are being read again, to confirm one is gone
  const [isConfirmingDeletedKeys, setIsConfirmingDeletedKeys] = useState(false);
  // A refusal can come back after the user moved to another run. Its form is
  // dropped: it would hold one run's inputs on the other's version. A
  // template being saved from one run closes too.
  if (rerunForm && rerunForm.runId !== run?.id) setRerunForm(null);
  if (templateRunId && templateRunId !== run?.id) setTemplateRunId(null);
  const isCreateTemplateModalOpen = templateRunId !== null;

  function setIsCreateTemplateModalOpen(open: boolean) {
    setTemplateRunId(open && run ? run.id : null);
  }
  // It reruns the workflow version the run ran, read when it isn't the current one
  const runVersion = useVersionAgent({
    agent,
    source: run,
    enabled: rerunForm !== null,
  });

  const canStop = run?.status === "RUNNING" || run?.status === "QUEUED";

  const canRunManually = !agent?.trigger_setup_info;
  const organizationId = agent?.organization_id ?? null;
  const teamId = agent?.team_id ?? null;

  const { mutateAsync: stopRun, isPending: isStopping } =
    usePostV1StopGraphExecution({
      request: getTenantRequestInit(organizationId, teamId),
    });

  const { mutateAsync: executeRun, isPending: isRunningAgain } =
    usePostV1ExecuteGraphAgent({
      request: getTenantRequestInit(organizationId, teamId),
    });

  const { mutateAsync: createPreset, isPending: isCreatingTemplate } =
    usePostV2CreateANewPreset({
      request: getTenantRequestInit(organizationId, teamId),
    });

  async function handleStopRun() {
    try {
      await stopRun({
        graphId: run?.graph_id ?? "",
        graphExecId: run?.id ?? "",
      });

      toast({ title: "Run stopped" });

      await queryClient.invalidateQueries({
        queryKey: getTeamScopedQueryKey(
          getGetV1ListGraphExecutionsQueryKey(agentGraphId),
          organizationId,
          teamId,
        ),
      });
    } catch (error: unknown) {
      toast({
        title: "Failed to stop run",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    }
  }

  async function handleRunAgain() {
    if (!run) {
      toast({
        title: "Run not found",
        description: "Run not found",
        variant: "destructive",
      });
      return;
    }

    // A key the run used was deleted: the server would refuse it, so the run
    // form opens with the run's inputs for the user to pick another key
    const deletedKeys = await confirmDeletedKeys(run);
    if (deletedKeys.length > 0) {
      setRerunForm(getRerunForm(run, deletedKeys));
      return;
    }

    try {
      const res = await executeRun({
        graphId: run.graph_id,
        graphVersion: run.graph_version,
        data: {
          inputs: run.inputs || {},
          credentials_inputs: run.credential_inputs || {},
          source: "library",
        },
      });
      toast({ title: "Run started" });

      const newRunId = okData(res)?.id;

      await queryClient.invalidateQueries({
        queryKey: getTeamScopedQueryKey(
          getGetV1ListGraphExecutionsQueryKey(agentGraphId),
          organizationId,
          teamId,
        ),
      });

      if (newRunId && onSelectRun) onSelectRun(newRunId);
    } catch (error: unknown) {
      await handleRunAgainError(run, error);
    }
  }

  // The page read the user's keys when it loaded, so a key added since, in
  // another tab or on another device, isn't among them. Before a key is called
  // deleted the keys are read again; when that fails, the server decides.
  async function confirmDeletedKeys(checkedRun: GraphExecution) {
    const missing = getDeletedKeys(checkedRun.credential_inputs, allProviders);
    if (missing.length === 0) return missing;
    const saved = await readKeysAgain(checkedRun);
    if (!saved) return [];
    const deleted = checkDeletedKeys(
      missing,
      checkedRun.credential_inputs,
      saved,
    );
    // The page's own list catches up with what the read found, keys saved
    // since included, so the form's pickers offer them
    credentialsActions?.reload();
    return deleted;
  }

  // The run's keys the server refused as unknown. The user's saved keys tell
  // which are the platform's; a refusal can come back before the page has
  // loaded them, and then they are read here, as the check before a rerun does.
  async function findRefusedKeys(failedRun: GraphExecution, error: unknown) {
    const credentials = failedRun.credential_inputs;
    const savedKeys = getSavedKeys(latestProviders.current);
    if (savedKeys) return getRefusedKeys(error, credentials, savedKeys);
    if (!refusesRunKeys(error, credentials)) return [];
    return getRefusedKeys(error, credentials, await readKeysAgain(failedRun));
  }

  // The user's keys as the server has them now, with Rerun busy meanwhile;
  // none when the read fails
  async function readKeysAgain(source: GraphExecution) {
    setIsConfirmingDeletedKeys(true);
    try {
      return await readSavedKeys(
        getTenantRequestInit(
          source.organization_id ?? null,
          source.team_id ?? null,
        ),
        place,
      );
    } finally {
      setIsConfirmingDeletedKeys(false);
    }
  }

  async function handleRunAgainError(
    failedRun: GraphExecution,
    error: unknown,
  ) {
    // The server refused one of the run's keys as unknown: it was deleted,
    // e.g. in another tab. The page's keys are reloaded, and the run form
    // opens to pick another.
    const refusedKeys = await findRefusedKeys(failedRun, error);
    if (refusedKeys.length > 0) {
      credentialsActions?.reload();
      setRerunForm(getRerunForm(failedRun, refusedKeys));
      toast({
        title: "Failed to start run",
        description: describeDeletedKeys(refusedKeys),
        variant: "destructive",
      });
      return;
    }
    // Lists each step's error from node_errors, not just the summary message
    toast({
      title: "Failed to start run",
      description:
        error instanceof Error
          ? formatValidationError(error, {
              graph_id: failedRun.graph_id,
              graph_version: failedRun.graph_version,
              organization_id: failedRun.organization_id ?? null,
              team_id: failedRun.team_id ?? null,
            })
          : "An unexpected error occurred.",
      variant: "destructive",
      duration: 10000,
    });
  }

  function handleRerunFormOpenChange(open: boolean) {
    if (!open) setRerunForm(null);
  }

  function handleShowDeleteDialog(open: boolean) {
    setShowDeleteDialog(open);
  }

  async function handleCreateTemplate(name: string, description: string) {
    if (!run) {
      toast({
        title: "Run not found",
        description: "Cannot create template from missing run",
        variant: "destructive",
      });
      return false;
    }

    try {
      // A failed save throws: the API client raises on any non-2xx answer.
      await createPreset({
        data: {
          name,
          description,
          graph_execution_id: run.id,
        },
      });

      toast({
        title: "Template created",
      });

      if (agent) {
        queryClient.invalidateQueries({
          queryKey: getGetV2ListPresetsQueryKey({
            graph_id: agent.graph_id,
          }),
        });
      }

      return true;
    } catch (error: unknown) {
      toast({
        title: "Failed to create template",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
      return false;
    }
  }

  // Open in builder URL helper
  const openInBuilderHref = run
    ? getBuilderHref({
        graphId: run.graph_id,
        graphVersion: run.graph_version,
        executionId: run.id,
        organizationId: run.organization_id ?? null,
        teamId: run.team_id ?? null,
      })
    : undefined;

  return {
    openInBuilderHref,
    showDeleteDialog,
    canStop,
    isStopping,
    canRunManually,
    isRunningAgain,
    handleShowDeleteDialog,
    handleStopRun,
    handleRunAgain,
    rerunForm,
    // The workflow at the run's version, once it's known
    rerunAgent:
      rerunForm && runVersion.versionAgent
        ? {
            ...runVersion.versionAgent,
            organization_id: run?.organization_id ?? null,
            team_id: run?.team_id ?? null,
          }
        : undefined,
    isOpeningRerunForm:
      isConfirmingDeletedKeys || (rerunForm !== null && runVersion.isLoading),
    hasRerunVersionError: rerunForm !== null && runVersion.hasError,
    isRetryingRerunVersion: runVersion.isRetrying,
    retryRerunVersion: runVersion.retry,
    handleRerunFormOpenChange,
    handleCreateTemplate,
    isCreatingTemplate,
    isCreateTemplateModalOpen,
    setIsCreateTemplateModalOpen,
  } as const;
}

"use client";

import { getGetV1ListGraphExecutionsQueryKey } from "@/app/api/__generated__/endpoints/graphs/graphs";
import {
  getGetV2GetASpecificPresetQueryKey,
  getGetV2ListPresetsQueryKey,
  usePatchV2UpdateAnExistingPreset,
  usePostV2ExecuteAPreset,
} from "@/app/api/__generated__/endpoints/presets/presets";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import type { LibraryAgentPresetUpdatable } from "@/app/api/__generated__/models/libraryAgentPresetUpdatable";
import { okData } from "@/app/api/helpers";
import {
  getTenantRequestInit,
  getTeamScopedQueryKey,
} from "@/components/contextual/TeamPicker/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";

// The 409 code a template run gets when its saved keys changed since the
// form loaded; the backend's `PRESET_CREDENTIALS_CHANGED` in
// backend/api/features/library/routes/presets.py.
export const PRESET_CREDENTIALS_CHANGED = "preset_credentials_changed";

type Args = {
  templateId: string;
  graphId: string;
  organizationId: string | null;
  teamId: string | null;
  onSaved: (preset: LibraryAgentPreset) => void;
  onSaveError: (
    error: unknown,
    variables: { presetId: string; data: LibraryAgentPresetUpdatable },
  ) => void;
  onRunCreated?: (execution: GraphExecutionMeta) => void;
  onCredentialsConflict: (presetId: string) => void;
};

/** Saving the template and starting a task from it. */
export function useTemplateMutations({
  templateId,
  graphId,
  organizationId,
  teamId,
  onSaved,
  onSaveError,
  onRunCreated,
  onCredentialsConflict,
}: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();

  const updateMutation = usePatchV2UpdateAnExistingPreset({
    request: getTenantRequestInit(organizationId, teamId),
    mutation: {
      onSuccess: (response) => {
        if (response.status === 200) {
          toast({
            title: "Template updated",
          });
          // The form takes what was stored, once; the refetch below is a
          // re-read of the same preset, so it leaves the form alone.
          const saved = okData(response);
          if (saved) onSaved(saved);
          queryClient.invalidateQueries({
            queryKey: getTeamScopedQueryKey(
              getGetV2GetASpecificPresetQueryKey(templateId),
              organizationId,
              teamId,
            ),
          });
          queryClient.invalidateQueries({
            queryKey: getTeamScopedQueryKey(
              getGetV2ListPresetsQueryKey({ graph_id: graphId }),
              organizationId,
              teamId,
            ),
          });
        }
      },
      onError: (error: any, variables) => {
        onSaveError(error, variables);
        toast({
          title: "Failed to update template",
          description: error.message || "An unexpected error occurred.",
          variant: "destructive",
        });
      },
    },
  });

  const executeMutation = usePostV2ExecuteAPreset({
    request: getTenantRequestInit(organizationId, teamId),
    mutation: {
      onSuccess: (response) => {
        if (response.status === 200) {
          const execution = okData(response);
          if (execution) {
            toast({
              title: "Task started",
            });
            queryClient.invalidateQueries({
              queryKey: getTeamScopedQueryKey(
                getGetV1ListGraphExecutionsQueryKey(graphId),
                organizationId,
                teamId,
              ),
            });
            onRunCreated?.(execution);
          }
        }
      },
      onError: (error, { presetId }) => {
        // A paused or over-budget expert also returns 409.
        if (
          error instanceof ApiError &&
          error.status === 409 &&
          error.response?.detail?.code === PRESET_CREDENTIALS_CHANGED
        ) {
          onCredentialsConflict(presetId);
          // Refresh the stored keys without discarding local edits or retrying the run.
          void queryClient.invalidateQueries({
            queryKey: getGetV2GetASpecificPresetQueryKey(presetId),
          });
        }
        toast({
          title: "Failed to start task",
          description:
            error instanceof Error
              ? error.message
              : "An unexpected error occurred.",
          variant: "destructive",
        });
      },
    },
  });

  return { updateMutation, executeMutation };
}

"use client";

import { getGetV1ListGraphExecutionsQueryKey } from "@/app/api/__generated__/endpoints/graphs/graphs";
import {
  getGetV2GetASpecificPresetQueryKey,
  getGetV2ListPresetsQueryKey,
  useGetV2GetASpecificPreset,
  usePatchV2UpdateAnExistingPreset,
  usePostV2ExecuteAPreset,
} from "@/app/api/__generated__/endpoints/presets/presets";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import type { LibraryAgentPresetUpdatable } from "@/app/api/__generated__/models/libraryAgentPresetUpdatable";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import {
  getTenantRequestInit,
  getTeamScopedQueryKey,
} from "@/components/contextual/TeamPicker/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import type { CredentialsMetaInput } from "@/lib/autogpt-server-api/types";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import {
  emptyRequiredDates,
  emptyRequiredNumbers,
  missingInputsToast,
  readFormValues,
  withCalendarDates,
} from "../../modals/RunAgentInputs/helpers";
import {
  mergePresetInputs,
  splitPresetInputs,
} from "../SelectedTriggerView/helpers";
import { useSeedPresetForm } from "../shared/useSeedPresetForm";

type Args = {
  templateId: string;
  agent: LibraryAgent;
  onRunCreated?: (execution: GraphExecutionMeta) => void;
};

export function useSelectedTemplateView({
  templateId,
  agent,
  onRunCreated,
}: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const organizationId = agent.organization_id ?? null;
  const teamId = agent.team_id ?? null;
  const graphId = agent.graph_id;
  const inputSchema = agent.input_schema;
  const triggerConfigSchema = agent.trigger_setup_info?.config_schema;

  const query = useGetV2GetASpecificPreset(templateId, {
    request: getTenantRequestInit(organizationId, teamId),
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2GetASpecificPresetQueryKey(templateId),
        organizationId,
        teamId,
      ),
      enabled: !!templateId,
      select: okData,
    },
  });

  const [name, setName] = useState<string>("");
  const [description, setDescription] = useState<string>("");
  const [inputs, setInputs] = useState<Record<string, unknown>>({});
  // A detached triggered preset is filed here, so its inputs can carry the
  // trigger node's mask; keep the key so saving re-nests under the same one.
  const [triggerConfig, setTriggerConfig] = useState<Record<string, unknown>>(
    {},
  );
  const [maskKey, setMaskKey] = useState<string | null>(null);
  const [credentials, setCredentials] = useState<
    Record<string, CredentialsMetaInput>
  >({});

  function seedForm(preset: LibraryAgentPreset) {
    setName(preset.name || "");
    setDescription(preset.description || "");
    applyPresetInputs({
      presetInputs: preset.inputs,
      inputSchema,
      triggerConfigSchema,
    });
    setCredentials(preset.credentials || {});
  }

  const { applySaved, rememberFailedSave, seededPreset } = useSeedPresetForm({
    presetId: templateId,
    preset: query.data,
    seed: seedForm,
    organizationId,
    teamId,
  });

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
          if (saved) applySaved(saved);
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
      onError: (error: any, { presetId, data }) => {
        rememberFailedSave(presetId, data);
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
      onError: (error: any) => {
        toast({
          title: "Failed to start task",
          description: error.message || "An unexpected error occurred.",
          variant: "destructive",
        });
      },
    },
  });

  // The inputs to store or send, read as `readFormValues` reads a form's;
  // null, once the user is asked for it, if a required number was left
  // empty. `mergedOver` is what they are merged over, if anything.
  function readInputs(mergedOver?: Record<string, unknown>) {
    const missing = [
      ...emptyRequiredNumbers(inputSchema, inputs),
      ...emptyRequiredDates(inputSchema, inputs),
      ...emptyRequiredNumbers(triggerConfigSchema, triggerConfig),
      ...emptyRequiredDates(triggerConfigSchema, triggerConfig),
    ];
    if (missing.length > 0) {
      toast(missingInputsToast(missing));
      return null;
    }
    return mergePresetInputs({
      inputs: readFormValues(inputSchema, inputs, mergedOver),
      // A trigger's config is sent whole, under its mask key, so nothing of
      // the stored config is merged back into it.
      triggerConfig: readFormValues(triggerConfigSchema, triggerConfig),
      maskKey,
    });
  }

  function handleSaveChanges() {
    if (!query.data) return;

    const storedInputs = readInputs();
    if (!storedInputs) return;

    // Compare with the values that filled the form so a refetch cannot
    // turn another tab's edits into changes to send back.
    const base = seededPreset() ?? query.data;
    const updateData: LibraryAgentPresetUpdatable = {};
    if (name !== (base.name || "")) {
      updateData.name = name;
    }

    if (description !== (base.description || "")) {
      updateData.description = description;
    }

    const inputsChanged =
      JSON.stringify(storedInputs) !== JSON.stringify(base.inputs || {});

    const credentialsChanged =
      JSON.stringify(credentials) !== JSON.stringify(base.credentials || {});

    if (inputsChanged || credentialsChanged) {
      updateData.inputs = storedInputs;
      updateData.credentials = credentials;
    }

    updateMutation.mutate({
      presetId: templateId,
      data: updateData,
    });
  }

  function handleStartTask() {
    if (!query.data) return;

    // The backend merges what a task is started with over what the template
    // stores, so an emptied input it stores must be sent to clear it.
    const storedInputs = readInputs(
      splitPresetInputs(query.data.inputs).inputs,
    );
    if (!storedInputs) return;

    const inputsChanged =
      JSON.stringify(storedInputs) !== JSON.stringify(query.data.inputs || {});

    const credentialsChanged =
      JSON.stringify(credentials) !==
      JSON.stringify(query.data.credentials || {});

    // Use changed unpersisted inputs if applicable
    executeMutation.mutate({
      presetId: templateId,
      data: {
        inputs: inputsChanged ? storedInputs : undefined,
        credential_inputs: credentialsChanged ? credentials : undefined,
      },
    });
  }

  function setInputValue(key: string, value: any) {
    setInputs((prev) => ({ ...prev, [key]: value }));
  }

  function setTriggerConfigValue(key: string, value: any) {
    setTriggerConfig((prev) => ({ ...prev, [key]: value }));
  }

  function applyPresetInputs(args: {
    presetInputs: Record<string, unknown> | undefined;
    inputSchema: LibraryAgent["input_schema"];
    triggerConfigSchema:
      | NonNullable<LibraryAgent["trigger_setup_info"]>["config_schema"]
      | undefined;
  }) {
    const split = splitPresetInputs(args.presetInputs);
    setInputs(withCalendarDates(args.inputSchema, split.inputs));
    setTriggerConfig(
      withCalendarDates(args.triggerConfigSchema, split.triggerConfig),
    );
    setMaskKey(split.maskKey);
  }

  function setCredentialValue(key: string, value: CredentialsMetaInput) {
    setCredentials((prev) => ({ ...prev, [key]: value }));
  }

  const httpError =
    query.isSuccess && !query.data
      ? { status: 404, statusText: "Not found" }
      : undefined;

  return {
    template: query.data,
    isLoading: query.isLoading,
    error: query.error || httpError,
    name,
    setName,
    description,
    setDescription,
    inputs,
    setInputValue,
    triggerConfig,
    setTriggerConfigValue,
    hasTriggerConfig: maskKey !== null,
    credentials,
    setCredentialValue,
    handleSaveChanges,
    handleStartTask,
    isSaving: updateMutation.isPending,
    isStarting: executeMutation.isPending,
  } as const;
}

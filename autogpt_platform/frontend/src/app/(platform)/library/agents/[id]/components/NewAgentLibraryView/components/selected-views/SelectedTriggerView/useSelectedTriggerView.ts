"use client";

import {
  getGetV2GetASpecificPresetQueryKey,
  getGetV2ListPresetsQueryKey,
  useGetV2GetASpecificPreset,
  usePatchV2UpdateAnExistingPreset,
} from "@/app/api/__generated__/endpoints/presets/presets";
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
import { CredentialsProvidersContext } from "@/providers/agent-credentials/credentials-provider";
import { retryUnlessClientError } from "../../../helpers";
import {
  emptyRequiredDates,
  emptyRequiredNumbers,
  missingInputsToast,
  readFormValues,
  withCalendarDates,
} from "../../modals/RunAgentInputs/helpers";
import { useSeedPresetForm } from "../shared/useSeedPresetForm";
import {
  hasLostLogin,
  hasPickedLogins,
  mergeTriggerPresetInputs,
  splitTriggerPresetInputs,
  withoutLostLogins,
} from "./helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useContext, useState } from "react";

type Args = {
  triggerId: string;
  agent: LibraryAgent;
};

export function useSelectedTriggerView({ triggerId, agent }: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const allProviders = useContext(CredentialsProvidersContext);
  const organizationId = agent.organization_id ?? null;
  const teamId = agent.team_id ?? null;
  const graphId = agent.graph_id;
  const inputSchema = agent.input_schema;
  const triggerConfigSchema = agent.trigger_setup_info?.config_schema;

  const query = useGetV2GetASpecificPreset(triggerId, {
    request: getTenantRequestInit(organizationId, teamId),
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2GetASpecificPresetQueryKey(triggerId),
        organizationId,
        teamId,
      ),
      enabled: !!triggerId,
      select: okData,
      retry: retryUnlessClientError,
    },
  });

  const [name, setName] = useState<string>("");
  const [description, setDescription] = useState<string>("");
  const [inputs, setInputs] = useState<Record<string, any>>({});
  const [triggerConfig, setTriggerConfig] = useState<Record<string, any>>({});
  const [maskKey, setMaskKey] = useState<string | null>(null);
  const [credentials, setCredentials] = useState<
    Record<string, CredentialsMetaInput>
  >({});

  // The stored inputs, split into the graph's and the trigger's, each date as
  // the day the form shows.
  function applyPresetInputs(args: {
    presetInputs: Record<string, unknown> | undefined;
    inputSchema: LibraryAgent["input_schema"];
    triggerConfigSchema:
      | NonNullable<LibraryAgent["trigger_setup_info"]>["config_schema"]
      | undefined;
  }) {
    const split = splitTriggerPresetInputs(args.presetInputs);
    setInputs(withCalendarDates(args.inputSchema, split.inputs));
    setTriggerConfig(
      withCalendarDates(args.triggerConfigSchema, split.triggerConfig),
    );
    setMaskKey(split.maskKey);
  }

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

  const { applySaved, onSaveError, needsRetry, seededPreset } =
    useSeedPresetForm({
      presetId: triggerId,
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
            title: "Trigger updated",
          });
          // The form takes what was stored, once; the refetch below is a
          // re-read of the same preset, so it leaves the form alone.
          const saved = okData(response);
          if (saved) applySaved(saved);
          queryClient.invalidateQueries({
            queryKey: getTeamScopedQueryKey(
              getGetV2GetASpecificPresetQueryKey(triggerId),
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
          title: "Failed to update trigger",
          description: error.message || "An unexpected error occurred.",
          variant: "destructive",
        });
      },
    },
  });

  const lostLogin = query.data
    ? hasLostLogin({
        preset: query.data,
        loginField: agent.trigger_setup_info?.credentials_input_name,
        requiredFields:
          (agent.credentials_input_schema?.required as string[] | undefined) ??
          [],
        allProviders,
      })
    : null;

  function handleSaveChanges() {
    if (!query.data) return;

    // Without a mask key the backend reads every stored input as trigger config,
    // so a graph input saved now would land inside it.
    if (!maskKey && Object.keys(inputs).length > 0) {
      toast({
        title: "Failed to update trigger",
        description:
          "This trigger was saved in an older format. " +
          "Save its trigger settings first, then set its inputs.",
        variant: "destructive",
      });
      return;
    }

    const missing = [
      ...emptyRequiredNumbers(inputSchema, inputs),
      ...emptyRequiredDates(inputSchema, inputs),
      ...emptyRequiredNumbers(triggerConfigSchema, triggerConfig),
      ...emptyRequiredDates(triggerConfigSchema, triggerConfig),
    ];
    if (missing.length > 0) {
      toast(missingInputsToast(missing));
      return;
    }

    // Compare with the values that filled the form so a refetch cannot
    // turn another tab's edits into changes to send back.
    const base = seededPreset() ?? query.data;
    const updateData: LibraryAgentPresetUpdatable = {};
    if (needsRetry("name") || name !== (base.name || "")) {
      updateData.name = name;
    }

    if (needsRetry("description") || description !== (base.description || "")) {
      updateData.description = description;
    }

    // Send back the stored shape, so update_triggered_preset finds the trigger
    // config where it keeps it, read as `readFormValues` reads a form's.
    // Saving replaces every stored input, so nothing is merged over.
    const mergedInputs = mergeTriggerPresetInputs({
      inputs: readFormValues(inputSchema, inputs),
      triggerConfig: readFormValues(triggerConfigSchema, triggerConfig),
      maskKey,
    });

    const inputsChanged =
      JSON.stringify(mergedInputs) !== JSON.stringify(base.inputs || {});

    const credentialsChanged = query.data.webhook_id
      ? JSON.stringify(credentials) !== JSON.stringify(base.credentials || {})
      : hasPickedLogins({
          stored: base.credentials ?? {},
          form: credentials,
          allProviders,
        });

    // One that stopped is set up again from both, unless a login it needs is gone,
    // or may be: with a login that is gone, not even a new name would be saved.
    const restarts = !query.data.webhook_id && lostLogin === false;
    if (
      inputsChanged ||
      needsRetry("inputs") ||
      credentialsChanged ||
      needsRetry("credentials") ||
      restarts
    ) {
      updateData.inputs = mergedInputs;
      updateData.credentials = query.data.webhook_id
        ? credentials
        : withoutLostLogins(credentials, allProviders);
    }

    updateMutation.mutate({
      presetId: triggerId,
      data: updateData,
    });
  }

  function setInputValue(key: string, value: any) {
    setInputs((prev) => ({ ...prev, [key]: value }));
  }

  function setTriggerConfigValue(key: string, value: any) {
    setTriggerConfig((prev) => ({ ...prev, [key]: value }));
  }

  function setCredentialValue(key: string, value: CredentialsMetaInput) {
    setCredentials((prev) => ({ ...prev, [key]: value }));
  }

  const httpError =
    query.isSuccess && !query.data
      ? { status: 404, statusText: "Not found" }
      : undefined;

  return {
    trigger: query.data,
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
    credentials,
    setCredentialValue,
    handleSaveChanges,
    isSaving: updateMutation.isPending,
    lostLogin,
  } as const;
}

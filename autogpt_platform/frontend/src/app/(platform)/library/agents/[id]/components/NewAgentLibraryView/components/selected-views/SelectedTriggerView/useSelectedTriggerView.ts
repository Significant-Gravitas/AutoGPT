"use client";

import {
  getGetV2GetASpecificPresetQueryKey,
  getGetV2ListPresetsQueryKey,
  useGetV2GetASpecificPreset,
  usePatchV2UpdateAnExistingPreset,
} from "@/app/api/__generated__/endpoints/presets/presets";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import type { LibraryAgentPresetUpdatable } from "@/app/api/__generated__/models/libraryAgentPresetUpdatable";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import type { CredentialsMetaInput } from "@/lib/autogpt-server-api/types";
import { retryUnlessClientError } from "../../../helpers";
import {
  emptyRequiredDates,
  emptyRequiredNumbers,
  missingInputsToast,
  readFormValues,
  withCalendarDates,
} from "../../modals/RunAgentInputs/helpers";
import { useSeedPresetForm } from "../shared/useSeedPresetForm";
import { mergeTriggerPresetInputs, splitTriggerPresetInputs } from "./helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

type Args = {
  triggerId: string;
  graphId: string;
  // The schemas the form shows, so a stored date is read as the day it shows.
  inputSchema?: LibraryAgent["input_schema"];
  triggerConfigSchema?: NonNullable<
    LibraryAgent["trigger_setup_info"]
  >["config_schema"];
};

export function useSelectedTriggerView({
  triggerId,
  graphId,
  inputSchema,
  triggerConfigSchema,
}: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();

  const query = useGetV2GetASpecificPreset(triggerId, {
    query: {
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
    inputSchema: Args["inputSchema"];
    triggerConfigSchema: Args["triggerConfigSchema"];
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

  const { applySaved, seededPreset } = useSeedPresetForm({
    presetId: triggerId,
    preset: query.data,
    seed: seedForm,
  });

  const updateMutation = usePatchV2UpdateAnExistingPreset({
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
            queryKey: getGetV2GetASpecificPresetQueryKey(triggerId),
          });
          queryClient.invalidateQueries({
            queryKey: getGetV2ListPresetsQueryKey({ graph_id: graphId }),
          });
        }
      },
      onError: (error: any) => {
        toast({
          title: "Failed to update trigger",
          description: error.message || "An unexpected error occurred.",
          variant: "destructive",
        });
      },
    },
  });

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

    // Compared with what the form was filled from, so a field changed
    // elsewhere since is not sent back with its old value.
    const base = seededPreset() ?? query.data;

    const updateData: LibraryAgentPresetUpdatable = {};
    if (name !== (base.name || "")) {
      updateData.name = name;
    }

    if (description !== (base.description || "")) {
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

    const credentialsChanged =
      JSON.stringify(credentials) !== JSON.stringify(base.credentials || {});

    if (inputsChanged || credentialsChanged) {
      updateData.inputs = mergedInputs;
      updateData.credentials = credentials;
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
  } as const;
}

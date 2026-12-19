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
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import type { LibraryAgentPresetUpdatable } from "@/app/api/__generated__/models/libraryAgentPresetUpdatable";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useContext, useRef, useState } from "react";
import { CredentialsProvidersContext } from "@/providers/agent-credentials/credentials-provider";
import {
  type CredentialDraft,
  getTemplateCredentials,
  getTemplateFields,
} from "./helpers";
import { findOwnCredentialProvider } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/node-credentials";
import { useSavedNodeCredentials } from "../../modals/RunAgentModal/useSavedNodeCredentials";
import { useVersionAgent } from "../shared/useVersionAgent";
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

type TriggerConfigSchema = NonNullable<
  LibraryAgent["trigger_setup_info"]
>["config_schema"];

type Args = {
  templateId: string;
  graphId: string;
  // The schemas the form shows, so a stored date is read as the day it shows.
  inputSchema?: LibraryAgent["input_schema"];
  agent?: LibraryAgent;
  triggerConfigSchema?: TriggerConfigSchema;
  onRunCreated?: (execution: GraphExecutionMeta) => void;
};

export function useSelectedTemplateView({
  templateId,
  graphId,
  agent,
  inputSchema,
  triggerConfigSchema,
  onRunCreated,
}: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();

  const query = useGetV2GetASpecificPreset(templateId, {
    query: {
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
  const [credentialDraft, setCredentialDraft] = useState<CredentialDraft>({});
  const submittedCredentials = useRef(credentialDraft);
  // A preset stays on the workflow version it was saved against.
  const version = useVersionAgent({
    agent,
    source: query.data,
    enabled: !!query.data,
  });
  const providers = useContext(CredentialsProvidersContext);
  const templateFields = getTemplateFields(
    version.versionAgent?.credentials_input_schema,
    credentialDraft,
  );
  const { fields, required, awaitingStepKeys } = templateFields;
  const {
    nodeCredentials,
    hasNodeCredentialsError,
    retryNodeCredentials,
    isRetryingNodeCredentials,
    isLoadingNodeCredentials,
  } = useSavedNodeCredentials(
    version.versionAgent,
    !!query.data && awaitingStepKeys.length > 0,
  );

  const {
    credentials,
    runCredentials,
    displayedCredentials,
    clearedFields,
    usesStepKeys,
    needsCredentialSave,
    canStart: credentialsReady,
  } = getTemplateCredentials({
    ...templateFields,
    draft: credentialDraft,
    stored: query.data?.credentials,
    nodeCredentials,
    providers,
  });
  const canStart = (!agent || !!version.versionAgent) && credentialsReady;

  function fallbackProviderFor(key: string) {
    const choice = credentialDraft[key];
    if (choice) return choice.provider;
    // Mounting a picker can select its only key before the saved one arrives.
    if (
      usesStepKeys.has(key) ||
      (awaitingStepKeys.includes(key) &&
        (isLoadingNodeCredentials || hasNodeCredentialsError))
    ) {
      return undefined;
    }
    const field = fields[key];
    return field && findOwnCredentialProvider(field, providers);
  }

  function seedForm(preset: LibraryAgentPreset, source: "load" | "save") {
    setName(preset.name || "");
    setDescription(preset.description || "");
    applyPresetInputs({
      presetInputs: preset.inputs,
      inputSchema,
      triggerConfigSchema,
    });
    // The API omits empty fields. Keep provider choices and deliberate
    // clears after a save, but never carry them to another template.
    const unfilled =
      source === "save"
        ? Object.fromEntries(
            Object.entries(credentialDraft).filter(
              ([, value]) => !value || !("id" in value),
            ),
          )
        : {};
    // A provider change or clear made during the request belongs to the next save.
    const submitted = submittedCredentials.current;
    setCredentialDraft((current) =>
      source === "save" && current !== submitted
        ? current
        : { ...unfilled, ...preset.credentials },
    );
  }

  const applySaved = useSeedPresetForm({
    presetID: templateId,
    preset: query.data,
    seed: seedForm,
  });

  const updateMutation = usePatchV2UpdateAnExistingPreset({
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
            queryKey: getGetV2GetASpecificPresetQueryKey(templateId),
          });
          queryClient.invalidateQueries({
            queryKey: getGetV2ListPresetsQueryKey({ graph_id: graphId }),
          });
        }
      },
      onError: (error: any) => {
        toast({
          title: "Failed to update template",
          description: error.message || "An unexpected error occurred.",
          variant: "destructive",
        });
      },
    },
  });

  const executeMutation = usePostV2ExecuteAPreset({
    mutation: {
      onSuccess: (response) => {
        if (response.status === 200) {
          const execution = okData(response);
          if (execution) {
            toast({
              title: "Task started",
            });
            queryClient.invalidateQueries({
              queryKey: getGetV1ListGraphExecutionsQueryKey(graphId),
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

    const updateData: LibraryAgentPresetUpdatable = {};
    if (name !== (query.data.name || "")) {
      updateData.name = name;
    }

    if (description !== (query.data.description || "")) {
      updateData.description = description;
    }

    const inputsChanged =
      JSON.stringify(storedInputs) !== JSON.stringify(query.data.inputs || {});

    const credentialsChanged =
      JSON.stringify(credentials) !==
      JSON.stringify(query.data.credentials || {});

    if (inputsChanged || credentialsChanged) {
      updateData.inputs = storedInputs;
      updateData.credentials = credentials;
    }

    submittedCredentials.current = credentialDraft;
    updateMutation.mutate({
      presetId: templateId,
      data: updateData,
    });
  }

  function handleStartTask() {
    if (!query.data || !canStart) return;

    // The backend merges what a task is started with over what the template
    // stores, so an emptied input it stores must be sent to clear it.
    const storedInputs = readInputs(
      splitPresetInputs(query.data.inputs).inputs,
    );
    if (!storedInputs) return;

    const inputsChanged =
      JSON.stringify(storedInputs) !== JSON.stringify(query.data.inputs || {});

    const credentialsChanged =
      JSON.stringify(runCredentials) !==
      JSON.stringify(query.data.credentials || {});

    // Use changed unpersisted inputs if applicable
    executeMutation.mutate({
      presetId: templateId,
      data: {
        inputs: inputsChanged ? storedInputs : undefined,
        credential_inputs: credentialsChanged ? runCredentials : undefined,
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
    inputSchema: Args["inputSchema"];
    triggerConfigSchema: Args["triggerConfigSchema"];
  }) {
    const split = splitPresetInputs(args.presetInputs);
    setInputs(withCalendarDates(args.inputSchema, split.inputs));
    setTriggerConfig(
      withCalendarDates(args.triggerConfigSchema, split.triggerConfig),
    );
    setMaskKey(split.maskKey);
  }

  function setCredentialValue(key: string, value?: CredentialDraft[string]) {
    setCredentialDraft((prev) => ({ ...prev, [key]: value }));
  }

  const httpError =
    query.isSuccess && !query.data
      ? { status: 404, statusText: "Not found" }
      : undefined;

  return {
    template: query.data,
    versionAgent: version.versionAgent,
    requiredCredentials: required,
    usesStepKeys,
    needsCredentialSave,
    hasNodeCredentialsError,
    retryNodeCredentials,
    isRetryingNodeCredentials,
    isLoadingNodeCredentials,
    fallbackProviderFor,
    clearedFields,
    hasVersionError: version.hasError,
    retryVersion: version.isRetrying ? undefined : version.retry,
    isLoading: query.isLoading || version.isLoading,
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
    credentials: displayedCredentials,
    canStart,
    setCredentialValue,
    handleSaveChanges,
    handleStartTask,
    isSaving: updateMutation.isPending,
    isStarting: executeMutation.isPending,
  } as const;
}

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
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import isEqual from "lodash/isEqual";
import { useContext, useRef, useState } from "react";
import { CredentialsProvidersContext } from "@/providers/agent-credentials/credentials-provider";
import {
  type CredentialDraft,
  fallbackProviderFor,
  getTemplateCredentials,
  getTemplateFields,
  keepInputEdits,
} from "./helpers";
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
  const [credentialDraft, setCredentialDraft] = useState<CredentialDraft>({});
  // Saving inputs also replaces the preset's credentials. Compare the latest
  // server copy with the draft's baseline before allowing either action.
  const [baseline, setBaseline] = useState<LibraryAgentPreset>();
  const [conflictID, setConflictID] = useState<string>();
  // Stored keys the picker reported as deleted, by field. They stay in the
  // draft for the server's removed-key validation, but the picker shows the
  // field as empty so it asks for a replacement.
  const [removedKeyIDs, setRemovedKeyIDs] = useState<Record<string, string>>(
    {},
  );
  // The first response seeds the form. Only a later change is a conflict.
  const seeded = baseline?.id === templateId;
  const credentialsOutdated =
    conflictID === templateId ||
    (seeded &&
      !isEqual(baseline.credentials ?? {}, query.data?.credentials ?? {}));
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
  // An explicit choice wins, but retry and restoring the step assignments
  // must remain available after choosing a provider during a lookup.
  const needsStepLookup = templateFields.requiredChoices.some(
    (key) => !query.data?.credentials?.[key] && !fields[key].default,
  );
  const {
    nodeCredentials,
    stepInputs,
    hasNodeCredentialsError,
    retryNodeCredentials,
    isRetryingNodeCredentials,
    isLoadingNodeCredentials,
  } = useSavedNodeCredentials(
    version.versionAgent,
    !!query.data && needsStepLookup,
  );

  const {
    credentials,
    runCredentials,
    displayedCredentials,
    clearedFields,
    usesStepKeys,
    restorableStepKeys,
    fieldsWithoutOverride,
    incompleteFields,
    needsCredentialSave,
    canStart: credentialsReady,
  } = getTemplateCredentials({
    ...templateFields,
    draft: credentialDraft,
    stored: query.data?.credentials,
    nodeCredentials,
    stepInputs,
    providers,
  });
  const canStart =
    !credentialsOutdated &&
    (!agent || !!version.versionAgent) &&
    credentialsReady;

  function providerFor(key: string) {
    return fallbackProviderFor(
      credentialDraft[key],
      fields[key],
      providers,
      usesStepKeys.has(key) ||
        incompleteFields.has(key) ||
        (awaitingStepKeys.includes(key) &&
          (isLoadingNodeCredentials || hasNodeCredentialsError)),
    );
  }

  function seedForm(preset: LibraryAgentPreset, source: "load" | "save") {
    setName(preset.name || "");
    setDescription(preset.description || "");
    const form = presetFormInputs(preset);
    setInputs(form.inputs);
    setTriggerConfig(form.triggerConfig);
    setMaskKey(form.maskKey);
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
    setBaseline(preset);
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
          error.response?.detail?.code === "preset_credentials_changed"
        ) {
          setConflictID(presetId);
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

  function reloadCredentials() {
    if (!query.data || query.isFetching || !seeded) return;
    if (query.isError) {
      void query.refetch();
      return;
    }
    const before = presetFormInputs(baseline);
    const latest = presetFormInputs(query.data);
    if (name === (baseline.name || "")) setName(query.data.name || "");
    if (description === (baseline.description || "")) {
      setDescription(query.data.description || "");
    }
    setInputs(
      keepInputEdits(before.inputs, inputs, latest.inputs, inputSchema),
    );
    setTriggerConfig(
      before.maskKey === latest.maskKey
        ? keepInputEdits(
            before.triggerConfig,
            triggerConfig,
            latest.triggerConfig,
            triggerConfigSchema,
          )
        : latest.triggerConfig,
    );
    setMaskKey(latest.maskKey);
    setConflictID(undefined);
    setBaseline(query.data);
    setCredentialDraft({ ...query.data.credentials });
  }

  function handleSaveChanges() {
    if (!query.data || credentialsOutdated) return;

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
        step_credential_fields: fieldsWithoutOverride.length
          ? fieldsWithoutOverride
          : undefined,
      },
    });
  }

  function setInputValue(key: string, value: any) {
    setInputs((prev) => ({ ...prev, [key]: value }));
  }

  function setTriggerConfigValue(key: string, value: any) {
    setTriggerConfig((prev) => ({ ...prev, [key]: value }));
  }

  function presetFormInputs(preset: LibraryAgentPreset) {
    const split = splitPresetInputs(preset.inputs);
    return {
      inputs: withCalendarDates(inputSchema, split.inputs),
      triggerConfig: withCalendarDates(
        triggerConfigSchema,
        split.triggerConfig,
      ),
      maskKey: split.maskKey,
    };
  }

  function setCredentialValue(key: string, value?: CredentialDraft[string]) {
    setCredentialDraft((prev) => ({ ...prev, [key]: value }));
  }

  function handlePickerChange(key: string, value?: CredentialDraft[string]) {
    const stored = query.data?.credentials?.[key];
    // A deleted preset key is reported by the picker, not cleared by the
    // user. Keep it for the server's removed-key validation on simple fields.
    if (
      !value &&
      stored &&
      required.includes(key) &&
      !templateFields.requiredChoices.includes(key) &&
      displayedCredentials[key]?.id === stored.id &&
      !providers?.[stored.provider]?.savedCredentials.some(
        (credential) => credential.id === stored.id,
      )
    ) {
      setRemovedKeyIDs((prev) =>
        prev[key] === stored.id ? prev : { ...prev, [key]: stored.id },
      );
      return;
    }
    setCredentialValue(key, value);
  }

  function restoreStepKeys(key: string) {
    setCredentialDraft((prev) => {
      const next = { ...prev };
      delete next[key];
      return next;
    });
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
    restorableStepKeys,
    restoreStepKeys,
    incompleteFields,
    credentialsOutdated,
    awaitingStepKeys,
    refreshingCredentials: query.isFetching,
    refreshFailed: query.isError,
    reloadCredentials,
    needsCredentialSave,
    hasNodeCredentialsError,
    retryNodeCredentials,
    isRetryingNodeCredentials,
    isLoadingNodeCredentials,
    fallbackProviderFor: providerFor,
    clearedFields,
    hasVersionError: version.hasError,
    retryVersion: version.isRetrying ? undefined : version.retry,
    isLoading: query.isLoading || (!!query.data && !seeded),
    isLoadingVersion: version.isLoading,
    error:
      query.data && credentialsOutdated ? undefined : query.error || httpError,
    name,
    setName,
    description,
    setDescription,
    inputs,
    setInputValue,
    triggerConfig,
    setTriggerConfigValue,
    hasTriggerConfig: maskKey !== null,
    credentials: hideRemovedKeys(displayedCredentials, removedKeyIDs),
    canStart,
    setCredentialValue,
    handlePickerChange,
    handleSaveChanges,
    handleStartTask,
    isSaving: updateMutation.isPending,
    isStarting: executeMutation.isPending,
  } as const;
}

function hideRemovedKeys<T extends { id?: string } | undefined>(
  credentials: Record<string, T>,
  removedKeyIDs: Record<string, string>,
): Record<string, T | undefined> {
  const shown: Record<string, T | undefined> = { ...credentials };
  for (const [key, id] of Object.entries(removedKeyIDs)) {
    if (shown[key]?.id === id) shown[key] = undefined;
  }
  return shown;
}

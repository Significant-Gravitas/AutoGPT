"use client";

import {
  getGetV2GetASpecificPresetQueryKey,
  useGetV2GetASpecificPreset,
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
import isEqual from "lodash/isEqual";
import { useRef, useState } from "react";
import { keepInputEdits } from "./helpers";
import { useTemplateCredentials } from "./useTemplateCredentials";
import { useTemplateMutations } from "./useTemplateMutations";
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
  // Saving inputs also replaces the preset's credentials. Compare the latest
  // server copy with the draft's baseline before allowing either action.
  const [baseline, setBaseline] = useState<LibraryAgentPreset>();
  const [conflictID, setConflictID] = useState<string>();
  // The first response seeds the form. Only a later change is a conflict.
  const seeded = baseline?.id === templateId;
  const credentialsOutdated =
    conflictID === templateId ||
    (seeded &&
      !isEqual(baseline.credentials ?? {}, query.data?.credentials ?? {}));
  // A preset stays on the workflow version it was saved against.
  const version = useVersionAgent({
    agent,
    source: query.data,
    enabled: !!query.data,
  });
  const taskCredentials = useTemplateCredentials({
    template: query.data,
    versionAgent: version.versionAgent,
  });
  const {
    credentialDraft,
    setCredentialDraft,
    credentials,
    runCredentials,
    fieldsWithoutOverride,
  } = taskCredentials;
  const submittedCredentials = useRef(credentialDraft);
  const canStart =
    !credentialsOutdated &&
    (!agent || !!version.versionAgent) &&
    taskCredentials.canStart;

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

  const { applySaved, onSaveError, needsRetry, resetBaseline, seededPreset } =
    useSeedPresetForm({
      presetId: templateId,
      preset: query.data,
      seed: seedForm,
      organizationId,
      teamId,
    });

  const { updateMutation, executeMutation } = useTemplateMutations({
    templateId,
    graphId,
    organizationId,
    teamId,
    onSaved: applySaved,
    onSaveError,
    onRunCreated,
    onCredentialsConflict: setConflictID,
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
    resetBaseline(query.data);
    setCredentialDraft({ ...query.data.credentials });
  }

  function handleSaveChanges() {
    if (!query.data || credentialsOutdated) return;

    const storedInputs = readInputs();
    if (!storedInputs) return;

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

    const inputsChanged =
      JSON.stringify(storedInputs) !== JSON.stringify(base.inputs || {});

    const credentialsChanged =
      JSON.stringify(credentials) !== JSON.stringify(base.credentials || {});

    if (
      inputsChanged ||
      needsRetry("inputs") ||
      credentialsChanged ||
      needsRetry("credentials")
    ) {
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

  const httpError =
    query.isSuccess && !query.data
      ? { status: 404, statusText: "Not found" }
      : undefined;

  return {
    template: query.data,
    versionAgent: version.versionAgent,
    requiredCredentials: taskCredentials.requiredCredentials,
    usesStepKeys: taskCredentials.usesStepKeys,
    restorableStepKeys: taskCredentials.restorableStepKeys,
    restoreStepKeys: taskCredentials.restoreStepKeys,
    incompleteFields: taskCredentials.incompleteFields,
    credentialsOutdated,
    awaitingStepKeys: taskCredentials.awaitingStepKeys,
    refreshingCredentials: query.isFetching,
    refreshFailed: query.isError,
    reloadCredentials,
    needsCredentialSave: taskCredentials.needsCredentialSave,
    hasNodeCredentialsError: taskCredentials.hasNodeCredentialsError,
    retryNodeCredentials: taskCredentials.retryNodeCredentials,
    isRetryingNodeCredentials: taskCredentials.isRetryingNodeCredentials,
    isLoadingNodeCredentials: taskCredentials.isLoadingNodeCredentials,
    fallbackProviderFor: taskCredentials.fallbackProviderFor,
    clearedFields: taskCredentials.clearedFields,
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
    credentials: taskCredentials.shownCredentials,
    canStart,
    setCredentialValue: taskCredentials.setCredentialValue,
    handlePickerChange: taskCredentials.handlePickerChange,
    handleSaveChanges,
    handleStartTask,
    isSaving: updateMutation.isPending,
    isStarting: executeMutation.isPending,
  } as const;
}

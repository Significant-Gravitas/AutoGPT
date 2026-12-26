"use client";

import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api/types";
import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { RunCredentialField } from "@/components/contextual/CredentialsInput/components/RunCredentialField/RunCredentialField";
import { getProviderLabels } from "@/components/contextual/CredentialsInput/components/RunCredentialField/helpers";
import {
  getAgentCredentialsFields,
  getAgentInputFields,
  getTriggerConfigFields,
} from "../../modals/AgentInputsReadOnly/helpers";
import { RunAgentInputs } from "../../modals/RunAgentInputs/RunAgentInputs";
import { LoadingSelectedContent } from "../LoadingSelectedContent";
import { RunDetailCard } from "../RunDetailCard/RunDetailCard";
import { RunDetailHeader } from "../RunDetailHeader/RunDetailHeader";
import { SelectedViewLayout } from "../SelectedViewLayout";
import { SelectedTemplateActions } from "./components/SelectedTemplateActions";
import { WebhookTriggerCard } from "./components/WebhookTriggerCard";
import { useSelectedTemplateView } from "./useSelectedTemplateView";

interface Props {
  agent: LibraryAgent;
  templateId: string;
  onClearSelectedRun?: () => void;
  onRunCreated?: (execution: GraphExecutionMeta) => void;
  onSwitchToRunsTab?: () => void;
  banner?: React.ReactNode;
}

export function SelectedTemplateView({
  agent,
  templateId,
  onClearSelectedRun,
  onRunCreated,
  onSwitchToRunsTab,
  banner,
}: Props) {
  const {
    template,
    isLoading,
    isLoadingVersion,
    error,
    name,
    setName,
    description,
    setDescription,
    inputs,
    setInputValue,
    triggerConfig,
    setTriggerConfigValue,
    hasTriggerConfig,
    credentials,
    setCredentialValue,
    handlePickerChange,
    handleSaveChanges,
    handleStartTask,
    canStart,
    versionAgent,
    requiredCredentials,
    usesStepKeys,
    restorableStepKeys,
    restoreStepKeys,
    incompleteFields,
    isLoadingNodeCredentials,
    credentialsOutdated,
    awaitingStepKeys,
    refreshingCredentials,
    refreshFailed,
    reloadCredentials,
    needsCredentialSave,
    hasNodeCredentialsError,
    retryNodeCredentials,
    isRetryingNodeCredentials,
    fallbackProviderFor,
    clearedFields,
    hasVersionError,
    retryVersion,
    isSaving,
    isStarting,
  } = useSelectedTemplateView({
    templateId,
    agent,
    onRunCreated,
  });

  const agentInputFields = getAgentInputFields(agent);
  const agentCredentialsFields = versionAgent
    ? getAgentCredentialsFields(versionAgent)
    : {};
  const inputFields = Object.entries(agentInputFields);
  const credentialFields = Object.entries(agentCredentialsFields);
  const providerLabels = getProviderLabels(credentialFields);
  const triggerConfigFields = hasTriggerConfig
    ? Object.entries(getTriggerConfigFields(agent))
    : [];

  if (error) {
    return (
      <ErrorCard
        responseError={
          error
            ? {
                message: String(
                  (error as unknown as { message?: string })?.message ||
                    "Failed to load template",
                ),
              }
            : undefined
        }
        httpError={
          (error as any)?.status
            ? {
                status: (error as any).status,
                statusText: (error as any).statusText,
              }
            : undefined
        }
        context="template"
      />
    );
  }

  if (isLoading) {
    return <LoadingSelectedContent agent={agent} />;
  }

  if (!template) {
    return null;
  }

  const templateOrTrigger = agent.trigger_setup_info ? "Trigger" : "Template";
  const hasWebhook = !!template.webhook_id && template.webhook;

  return (
    <div className="flex h-full w-full gap-4">
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <SelectedViewLayout agent={agent} banner={banner}>
          <div className="flex flex-col gap-4">
            <RunDetailHeader agent={agent} run={undefined} />

            {hasWebhook && agent.trigger_setup_info && (
              <WebhookTriggerCard
                template={template}
                triggerSetupInfo={agent.trigger_setup_info}
              />
            )}

            <RunDetailCard title={`${templateOrTrigger} Details`}>
              <div className="flex flex-col gap-2">
                <Input
                  id="template-name"
                  label="Name"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder={`Enter ${templateOrTrigger.toLowerCase()} name`}
                />

                <Input
                  id="template-description"
                  label="Description"
                  type="textarea"
                  rows={3}
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder={`Enter ${templateOrTrigger.toLowerCase()} description`}
                />
              </div>
            </RunDetailCard>

            {triggerConfigFields.length > 0 && (
              <RunDetailCard title="Trigger Configuration">
                <div className="flex flex-col gap-4">
                  {triggerConfigFields.map(([key, inputSubSchema]) => (
                    <RunAgentInputs
                      key={key}
                      schema={inputSubSchema}
                      value={triggerConfig[key] ?? inputSubSchema.default}
                      placeholder={inputSubSchema.description}
                      onChange={(value) => setTriggerConfigValue(key, value)}
                    />
                  ))}
                </div>
              </RunDetailCard>
            )}

            {inputFields.length > 0 && (
              <RunDetailCard title="Your Input">
                <div className="flex flex-col gap-4">
                  {inputFields.map(([key, inputSubSchema]) => (
                    <RunAgentInputs
                      key={key}
                      schema={inputSubSchema}
                      value={inputs[key] ?? inputSubSchema.default}
                      placeholder={inputSubSchema.description}
                      onChange={(value) => setInputValue(key, value)}
                      organizationId={agent.organization_id ?? null}
                      teamId={agent.team_id ?? null}
                    />
                  ))}
                </div>
              </RunDetailCard>
            )}

            {(isLoadingVersion ||
              credentialsOutdated ||
              hasVersionError ||
              credentialFields.length > 0) && (
              <RunDetailCard title="Task Credentials">
                {isLoadingVersion && (
                  <Text variant="body-sm" role="status">
                    Loading task credentials…
                  </Text>
                )}
                {credentialsOutdated && (
                  <div className="space-y-2">
                    <Text variant="body-sm" role="status">
                      Template credentials changed elsewhere. Reload saved keys
                      to replace your key selections and keep other edits.
                    </Text>
                    <Button
                      type="button"
                      variant="secondary"
                      onClick={reloadCredentials}
                      disabled={refreshingCredentials}
                    >
                      {refreshFailed
                        ? "Retry loading saved keys"
                        : "Reload saved keys"}
                    </Button>
                  </div>
                )}
                {hasVersionError && (
                  <ErrorCard
                    context="task credentials"
                    responseError={{
                      message: "Failed to load the template’s workflow version",
                    }}
                    onRetry={retryVersion}
                  />
                )}
                {hasNodeCredentialsError && (
                  <ErrorCard
                    context="saved step credentials"
                    responseError={{
                      message:
                        "Could not load the keys saved on this workflow’s steps. Pick a key or try again.",
                    }}
                    onRetry={
                      isRetryingNodeCredentials
                        ? undefined
                        : retryNodeCredentials
                    }
                  />
                )}
                {needsCredentialSave && (
                  <Text variant="body-sm" role="status">
                    Save changes to remove the stored key or choose a
                    replacement before starting.
                  </Text>
                )}
                <div className="flex flex-col gap-6">
                  {credentialFields.map(([key, inputSubSchema]) => (
                    <RunCredentialField
                      key={key}
                      isOptional={!requiredCredentials.includes(key)}
                      usesStepKeys={usesStepKeys.has(key)}
                      onRestoreStepKeys={
                        restorableStepKeys.has(key)
                          ? () => restoreStepKeys(key)
                          : undefined
                      }
                      waitingForKeys={
                        isLoadingNodeCredentials || hasNodeCredentialsError
                      }
                      incomplete={incompleteFields.has(key)}
                      autoSelect={
                        !clearedFields.has(key) &&
                        !incompleteFields.has(key) &&
                        !(
                          awaitingStepKeys.includes(key) &&
                          (isLoadingNodeCredentials || hasNodeCredentialsError)
                        )
                      }
                      providerLabel={providerLabels.get(key)}
                      fallbackProvider={fallbackProviderFor(key)}
                      onProviderChange={(provider) =>
                        setCredentialValue(key, { provider })
                      }
                      schema={
                        {
                          ...inputSubSchema,
                          discriminator: undefined,
                        } as BlockIOCredentialsSubSchema
                      }
                      selectedCredentials={
                        Object.hasOwn(credentials, key)
                          ? credentials[key]
                          : inputSubSchema.default
                      }
                      onSelectCredentials={(value) =>
                        setCredentialValue(key, value)
                      }
                      onAutoSelectCredentials={(value) =>
                        handlePickerChange(key, value)
                      }
                      siblingInputs={{ ...inputs, ...triggerConfig }}
                    />
                  ))}
                </div>
              </RunDetailCard>
            )}
          </div>
        </SelectedViewLayout>
      </div>
      {template ? (
        <div className="-mt-2 max-w-[3.75rem] flex-shrink-0">
          <SelectedTemplateActions
            agent={agent}
            templateId={template.id}
            onDeleted={onClearSelectedRun}
            onSaveChanges={credentialsOutdated ? undefined : handleSaveChanges}
            onStartTask={handleStartTask}
            canStart={canStart}
            isSaving={isSaving}
            isStarting={isStarting}
            onSwitchToRunsTab={onSwitchToRunsTab}
          />
        </div>
      ) : null}
    </div>
  );
}

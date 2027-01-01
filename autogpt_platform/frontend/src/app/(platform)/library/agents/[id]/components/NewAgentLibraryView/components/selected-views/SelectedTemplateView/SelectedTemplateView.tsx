"use client";

import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Input } from "@/components/atoms/Input/Input";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import {
  getAgentInputFields,
  getTriggerConfigFields,
} from "../../modals/AgentInputsReadOnly/helpers";
import { RunAgentInputs } from "../../modals/RunAgentInputs/RunAgentInputs";
import { LoadingSelectedContent } from "../LoadingSelectedContent";
import { RunDetailCard } from "../RunDetailCard/RunDetailCard";
import { RunDetailHeader } from "../RunDetailHeader/RunDetailHeader";
import { SelectedViewLayout } from "../SelectedViewLayout";
import { SelectedTemplateActions } from "./components/SelectedTemplateActions";
import { TemplateCredentialsCard } from "./components/TemplateCredentialsCard";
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
  const view = useSelectedTemplateView({
    templateId,
    agent,
    onRunCreated,
  });
  const {
    template,
    isLoading,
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
    handleSaveChanges,
    handleStartTask,
    canStart,
    credentialsOutdated,
    isSaving,
    isStarting,
  } = view;

  const agentInputFields = getAgentInputFields(agent);
  const inputFields = Object.entries(agentInputFields);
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
            <PlanLine
              organizationID={agent.organization_id ?? null}
              className="px-4"
            />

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

            <TemplateCredentialsCard
              {...view}
              siblingInputs={{ ...inputs, ...triggerConfig }}
            />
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

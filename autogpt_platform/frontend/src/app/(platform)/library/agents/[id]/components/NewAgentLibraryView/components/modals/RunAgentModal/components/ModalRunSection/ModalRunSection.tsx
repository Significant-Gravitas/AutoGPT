import { Input } from "@/components/atoms/Input/Input";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { CredentialsGroupedView } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/CredentialsGroupedView";
import { useRunPlace } from "@/components/contextual/CredentialsInput/run-place/RunPlaceProvider";
import { InformationTooltip } from "@/components/molecules/InformationTooltip/InformationTooltip";
import { useMemo } from "react";
import { RunAgentInputs } from "../../../RunAgentInputs/RunAgentInputs";
import { useRunAgentModalContext } from "../../context";
import { ModalSection } from "../ModalSection/ModalSection";
import { NodeCredentialsNotice } from "../NodeCredentialsNotice/NodeCredentialsNotice";
import { WebhookTriggerBanner } from "../WebhookTriggerBanner/WebhookTriggerBanner";

export function ModalRunSection() {
  const {
    agent,
    defaultRunType,
    presetName,
    setPresetName,
    presetDescription,
    setPresetDescription,
    inputValues,
    setInputValue,
    agentInputFields,
    triggerConfigValues,
    setTriggerConfigValue,
    triggerConfigFields,
    agentCredentialsInputFields,
    inputCredentials,
    setInputCredentialsValue,
    autoSelectInputCredentialsValue,
    clearedCredentialFields,
    credentialFieldsToPick,
    nodeCredentials,
    isResolvingCredentials,
    nodeCredentialsUnknown,
    isRetryingNodeCredentials,
    retryNodeCredentials,
  } = useRunAgentModalContext();
  const place = useRunPlace();
  const isTrigger =
    defaultRunType === "automatic-trigger" ||
    defaultRunType === "manual-trigger";

  const triggerConfigFieldEntries = Object.entries(triggerConfigFields || {});
  const inputFields = Object.entries(agentInputFields || {});

  const credentialFields = useMemo(() => {
    if (!agentCredentialsInputFields) return [];
    return Object.entries(agentCredentialsInputFields);
  }, [agentCredentialsInputFields]);

  const requiredCredentials = new Set(
    (agent.credentials_input_schema?.required as string[]) || [],
  );

  return (
    <div className="flex flex-col gap-4">
      {isTrigger ? (
        <ModalSection
          title="Task Trigger"
          subtitle="Set up a trigger for the workflow to run this task automatically"
        >
          <WebhookTriggerBanner />
          <div className="flex flex-col gap-4">
            <div className="flex flex-col space-y-2">
              <label className="flex items-center gap-1 text-body font-medium">
                Trigger Name
                <InformationTooltip description="Name of the trigger you are setting up" />
              </label>
              <Input
                id="trigger_name"
                label="Trigger Name"
                size="small"
                hideLabel
                value={presetName}
                placeholder="Enter trigger name"
                onChange={(e) => setPresetName(e.target.value)}
              />
            </div>
            <div className="flex flex-col space-y-2">
              <label className="flex items-center gap-1 text-body font-medium">
                Trigger Description
                <InformationTooltip description="Description of the trigger you are setting up" />
              </label>
              <Input
                id="trigger_description"
                label="Trigger Description"
                size="small"
                hideLabel
                value={presetDescription}
                placeholder="Enter trigger description"
                onChange={(e) => setPresetDescription(e.target.value)}
              />
            </div>
          </div>
        </ModalSection>
      ) : null}

      {triggerConfigFieldEntries.length > 0 ? (
        <ModalSection
          title="Trigger Configuration"
          subtitle="Configure what this trigger listens for"
        >
          {triggerConfigFieldEntries.map(([key, inputSubSchema]) => (
            <RunAgentInputs
              key={key}
              schema={inputSubSchema}
              value={triggerConfigValues[key] ?? inputSubSchema.default}
              placeholder={inputSubSchema.description}
              onChange={(value) => setTriggerConfigValue(key, value)}
              data-testid={`trigger-config-${key}`}
            />
          ))}
        </ModalSection>
      ) : null}

      {inputFields.length > 0 ? (
        <ModalSection
          title="Task Inputs"
          subtitle="Enter the information you want to provide to the workflow for this task"
        >
          {inputFields.map(([key, inputSubSchema]) => (
            <RunAgentInputs
              key={key}
              schema={inputSubSchema}
              value={inputValues[key] ?? inputSubSchema.default}
              placeholder={inputSubSchema.description}
              onChange={(value) => setInputValue(key, value)}
              data-testid={`agent-input-${key}`}
              organizationId={agent.organization_id ?? null}
              teamId={agent.team_id ?? null}
            />
          ))}
        </ModalSection>
      ) : null}

      {credentialFields.length > 0 ? (
        <ModalSection
          title={place ? "Connections" : "Task Credentials"}
          subtitle={
            place
              ? `${isTrigger ? "Each run" : "This run"} uses these connections.`
              : "These are the credentials the workflow will use to perform this task"
          }
        >
          {isResolvingCredentials ? (
            <Skeleton
              role="status"
              aria-label="Loading credentials"
              className="h-14 w-full"
            />
          ) : (
            <div className="flex flex-col gap-4">
              {nodeCredentialsUnknown ? (
                <NodeCredentialsNotice
                  isRetrying={isRetryingNodeCredentials}
                  onRetry={retryNodeCredentials}
                />
              ) : null}
              <CredentialsGroupedView
                credentialFields={credentialFields}
                requiredCredentials={requiredCredentials}
                inputCredentials={inputCredentials}
                inputValues={inputValues}
                onCredentialChange={setInputCredentialsValue}
                onAutoSelect={autoSelectInputCredentialsValue}
                nodeCredentials={nodeCredentials}
                nodeCredentialsUnknown={nodeCredentialsUnknown}
                clearedFields={clearedCredentialFields}
                fieldsToPick={credentialFieldsToPick}
              />
            </div>
          )}
        </ModalSection>
      ) : null}
    </div>
  );
}

"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { RunCredentialField } from "@/components/contextual/CredentialsInput/components/RunCredentialField/RunCredentialField";
import { getProviderLabels } from "@/components/contextual/CredentialsInput/components/RunCredentialField/helpers";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import type { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api/types";
import { getAgentCredentialsFields } from "../../../modals/AgentInputsReadOnly/helpers";
import { RunDetailCard } from "../../RunDetailCard/RunDetailCard";
import type { useSelectedTemplateView } from "../useSelectedTemplateView";

type TemplateView = ReturnType<typeof useSelectedTemplateView>;

type Props = Pick<
  TemplateView,
  | "versionAgent"
  | "isLoadingVersion"
  | "credentialsOutdated"
  | "refreshingCredentials"
  | "refreshFailed"
  | "reloadCredentials"
  | "hasVersionError"
  | "retryVersion"
  | "hasNodeCredentialsError"
  | "retryNodeCredentials"
  | "isRetryingNodeCredentials"
  | "isLoadingNodeCredentials"
  | "needsCredentialSave"
  | "requiredCredentials"
  | "usesStepKeys"
  | "restorableStepKeys"
  | "restoreStepKeys"
  | "incompleteFields"
  | "clearedFields"
  | "awaitingStepKeys"
  | "fallbackProviderFor"
  | "credentials"
  | "setCredentialValue"
  | "handlePickerChange"
> & {
  siblingInputs: Record<string, unknown>;
};

/** The template's key fields, with the notices for loading them, a
 * concurrent change to the stored keys, and a removed key to save. */
export function TemplateCredentialsCard({
  versionAgent,
  isLoadingVersion,
  credentialsOutdated,
  refreshingCredentials,
  refreshFailed,
  reloadCredentials,
  hasVersionError,
  retryVersion,
  hasNodeCredentialsError,
  retryNodeCredentials,
  isRetryingNodeCredentials,
  isLoadingNodeCredentials,
  needsCredentialSave,
  requiredCredentials,
  usesStepKeys,
  restorableStepKeys,
  restoreStepKeys,
  incompleteFields,
  clearedFields,
  awaitingStepKeys,
  fallbackProviderFor,
  credentials,
  setCredentialValue,
  handlePickerChange,
  siblingInputs,
}: Props) {
  const credentialFields = Object.entries(
    versionAgent ? getAgentCredentialsFields(versionAgent) : {},
  );
  const providerLabels = getProviderLabels(credentialFields);
  const waitingForKeys = isLoadingNodeCredentials || hasNodeCredentialsError;

  if (
    !isLoadingVersion &&
    !credentialsOutdated &&
    !hasVersionError &&
    credentialFields.length === 0
  ) {
    return null;
  }

  return (
    <RunDetailCard title="Task Credentials">
      {isLoadingVersion && (
        <Text variant="body-sm" role="status">
          Loading task credentials…
        </Text>
      )}
      {credentialsOutdated && (
        <div className="space-y-2">
          <Text variant="body-sm" role="status">
            Template credentials changed elsewhere. Reload saved keys to replace
            your key selections and keep other edits.
          </Text>
          <Button
            type="button"
            variant="secondary"
            onClick={reloadCredentials}
            disabled={refreshingCredentials}
          >
            {refreshFailed ? "Retry loading saved keys" : "Reload saved keys"}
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
          onRetry={isRetryingNodeCredentials ? undefined : retryNodeCredentials}
        />
      )}
      {needsCredentialSave && (
        <Text variant="body-sm" role="status">
          Save changes to remove the stored key or choose a replacement before
          starting.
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
            waitingForKeys={waitingForKeys}
            incomplete={incompleteFields.has(key)}
            autoSelect={
              !clearedFields.has(key) &&
              !incompleteFields.has(key) &&
              !(awaitingStepKeys.includes(key) && waitingForKeys)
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
            onSelectCredentials={(value) => setCredentialValue(key, value)}
            onAutoSelectCredentials={(value) => handlePickerChange(key, value)}
            siblingInputs={siblingInputs}
          />
        ))}
      </div>
    </RunDetailCard>
  );
}

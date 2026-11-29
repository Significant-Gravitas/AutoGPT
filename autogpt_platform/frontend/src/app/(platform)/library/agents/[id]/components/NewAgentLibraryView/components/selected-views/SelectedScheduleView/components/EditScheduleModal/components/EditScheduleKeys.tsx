import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { CredentialsGroupedView } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/CredentialsGroupedView";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { getDeletedKeysNotice } from "../schedule-keys";
import type { useEditScheduleKeys } from "../useEditScheduleKeys";
import { PendingKeysNotice } from "./PendingKeysNotice";

interface Props {
  keys: ReturnType<typeof useEditScheduleKeys>;
  inputValues: Record<string, unknown>;
  error?: string;
}

export function EditScheduleKeys({ keys, inputValues, error }: Props) {
  if (keys.hasVersionError) {
    return (
      <Alert variant="warning" aria-live="polite">
        <AlertDescription>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <Text variant="body">
              Couldn&apos;t load this schedule&apos;s keys. Saving keeps them as
              they are.
            </Text>
            <Button
              variant="secondary"
              size="small"
              loading={keys.isRetryingVersion}
              disabled={keys.isRetryingVersion}
              onClick={keys.retryVersion}
            >
              Try again
            </Button>
          </div>
        </AlertDescription>
      </Alert>
    );
  }

  if (keys.isLoading) {
    return (
      <Skeleton
        role="status"
        aria-label="Loading keys"
        className="h-14 w-full"
      />
    );
  }

  return (
    <div className="flex flex-col gap-4">
      {keys.deletedKeys.length > 0 ? (
        <Alert variant="warning">
          <AlertDescription>
            <Text variant="body">{getDeletedKeysNotice(keys.deletedKeys)}</Text>
          </AlertDescription>
        </Alert>
      ) : null}
      <PendingKeysNotice
        pendingKeys={keys.pendingKeys}
        onUseKeysShown={keys.handleTakePickerKeys}
      />
      <CredentialsGroupedView
        credentialFields={keys.credentialFields}
        requiredCredentials={keys.requiredCredentials}
        inputCredentials={keys.credentials}
        inputValues={inputValues}
        onCredentialChange={keys.handleChange}
        onAutoSelect={keys.handlePickerChange}
        onPickerChange={keys.handlePickerChange}
        clearedFields={keys.clearedFields}
        fieldsToPick={keys.fieldsToPick}
      />
      {error ? (
        <Text variant="small" tone="danger">
          {error}
        </Text>
      ) : null}
    </div>
  );
}

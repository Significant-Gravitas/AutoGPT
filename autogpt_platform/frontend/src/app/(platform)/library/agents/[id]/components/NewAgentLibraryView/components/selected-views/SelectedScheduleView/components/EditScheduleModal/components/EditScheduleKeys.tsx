import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { CredentialsGroupedView } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/CredentialsGroupedView";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { getDeletedKeysNotice } from "../schedule-keys-notices";
import type { useEditScheduleKeys } from "../useEditScheduleKeys";
import { KeysErrorNotice } from "./KeysErrorNotice";
import { PendingKeysNotice } from "./PendingKeysNotice";

interface Props {
  scheduleKeys: ReturnType<typeof useEditScheduleKeys>;
  inputValues: Record<string, unknown>;
  error?: string;
}

export function EditScheduleKeys({ scheduleKeys, inputValues, error }: Props) {
  // Under every state of the section: a notice can hold a key change too
  return (
    <div className="flex flex-col gap-4">
      <KeysContent scheduleKeys={scheduleKeys} inputValues={inputValues} />
      {error ? (
        <Text variant="small" tone="danger" role="alert">
          {error}
        </Text>
      ) : null}
    </div>
  );
}

function KeysContent({
  scheduleKeys,
  inputValues,
}: Pick<Props, "scheduleKeys" | "inputValues">) {
  if (scheduleKeys.hasVersionError) {
    return (
      <KeysErrorNotice
        text={
          scheduleKeys.hasKeyChanges
            ? "Couldn't load this schedule's keys, so your key change can't be saved yet."
            : "Couldn't load this schedule's keys. Saving keeps them as they are."
        }
        isRetrying={scheduleKeys.isRetryingVersion}
        onRetry={scheduleKeys.retryVersion}
      />
    );
  }

  if (scheduleKeys.hasSavedKeysError) {
    return (
      <KeysErrorNotice
        text={
          scheduleKeys.hasKeyChanges
            ? "Couldn't load your saved keys, so your key change can't be saved yet."
            : "Couldn't load your saved keys. Saving keeps this schedule's keys as they are."
        }
        isRetrying={scheduleKeys.isRetryingSavedKeys}
        onRetry={
          scheduleKeys.canRetrySavedKeys
            ? scheduleKeys.handleRetrySavedKeys
            : undefined
        }
      />
    );
  }

  if (scheduleKeys.isLoading) {
    return (
      <Skeleton
        role="status"
        aria-label="Loading keys"
        className="h-14 w-full"
      />
    );
  }

  return (
    <>
      {scheduleKeys.deletedKeys.length > 0 ? (
        <Alert variant="warning">
          <AlertDescription>
            <Text variant="body">
              {getDeletedKeysNotice(
                scheduleKeys.deletedKeys,
                scheduleKeys.fieldsToPick,
              )}
            </Text>
          </AlertDescription>
        </Alert>
      ) : null}
      <PendingKeysNotice
        pendingKeys={scheduleKeys.pendingKeys}
        onUseKeysShown={scheduleKeys.handleTakePickerKeys}
      />
      <CredentialsGroupedView
        credentialFields={scheduleKeys.credentialFields}
        requiredCredentials={scheduleKeys.requiredCredentials}
        inputCredentials={scheduleKeys.credentials}
        inputValues={inputValues}
        onCredentialChange={scheduleKeys.handleChange}
        // Neither the view's own pick nor a picker's is the user's: both wait,
        // pending, for the user to take them
        onAutoSelect={scheduleKeys.handlePickerChange}
        onPickerChange={scheduleKeys.handlePickerChange}
        clearedFields={scheduleKeys.clearedFields}
        fieldsToPick={scheduleKeys.fieldsToPick}
      />
    </>
  );
}

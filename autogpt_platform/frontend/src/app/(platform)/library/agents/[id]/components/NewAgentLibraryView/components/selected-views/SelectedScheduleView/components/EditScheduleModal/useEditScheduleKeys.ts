"use client";

import { getV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaInput } from "@/app/api/__generated__/models/credentialsMetaInput";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import type { CredentialFieldSchema } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/node-credentials";
import {
  CredentialsActionsContext,
  CredentialsProvidersContext,
  type CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { type ContextType, useContext, useEffect, useState } from "react";
import {
  checkDeletedKeys,
  getDeletedKeys,
  getSavedKeys,
} from "../../../shared/deleted-keys";
import { useVersionAgent } from "../../../shared/useVersionAgent";
import {
  getClearedFields,
  getFieldLabel,
  getPendingKeys,
  getUnpickedFields,
  getUnpickedFieldsError,
  hasChangedKeys,
  PENDING_KEYS_ERROR,
  type ScheduleKeysForm,
  setPickerKey,
  setUserKey,
  startScheduleKeysForm,
  takePickerKeys,
} from "./schedule-keys";

type CredentialsActions = ContextType<typeof CredentialsActionsContext>;

interface Args {
  /** The library's workflow. Without it the dialog leaves the keys alone. */
  agent?: LibraryAgent;
  schedule: GraphExecutionJobInfo;
  isOpen: boolean;
}

/**
 * The keys a schedule runs with, as Edit Schedule shows them: the fields of
 * the workflow version it runs, on its keys. Only the user's own picks change
 * them. A deleted key's field is left to pick, and a picker's own change waits
 * for the user to take it.
 */
export function useEditScheduleKeys({ agent, schedule, isOpen }: Args) {
  const allProviders = useContext(CredentialsProvidersContext);
  const credentialsActions = useContext(CredentialsActionsContext);
  const [form, setForm] = useState<ScheduleKeysForm | null>(null);
  const version = useVersionAgent({ agent, source: schedule, enabled: isOpen });
  const schema = version.versionAgent?.credentials_input_schema;
  const properties = (schema?.properties ?? {}) as Record<
    string,
    CredentialFieldSchema
  >;
  const fields = Object.keys(properties);
  const requiredFields = (schema?.required as string[] | undefined) ?? [];
  const isStarted = form?.scheduleId === schedule.id;

  // A key the page doesn't list is checked with the server before the form
  // shows it as deleted
  useEffect(() => {
    if (!agent || !isOpen || isStarted || !allProviders) return;
    let isLatest = true;
    void findDeletedKeys(schedule, allProviders, credentialsActions).then(
      (deletedKeys) => {
        if (isLatest) setForm(startScheduleKeysForm(schedule, deletedKeys));
      },
    );
    return () => {
      isLatest = false;
    };
  }, [agent, allProviders, credentialsActions, isOpen, isStarted, schedule]);

  // As the dialog opens the keys start again from the schedule, at once when
  // the page lists every one of them
  function start() {
    const missing = allProviders
      ? getDeletedKeys(schedule.input_credentials ?? null, allProviders)
      : null;
    setForm(missing?.length === 0 ? startScheduleKeysForm(schedule, []) : null);
  }

  function update(change: (keys: ScheduleKeysForm) => ScheduleKeysForm) {
    setForm((keys) => keys && change(keys));
  }

  function handleChange(field: string, key?: CredentialsMetaInput) {
    update((keys) => setUserKey(keys, field, key));
  }

  function handlePickerChange(field: string, key?: CredentialsMetaInput) {
    update((keys) => setPickerKey(keys, field, key, schedule));
  }

  function handleTakePickerKeys() {
    update(takePickerKeys);
  }

  const current = isStarted ? form : null;
  const pendingKeys = current
    ? getPendingKeys(current, schedule, allProviders)
    : [];
  // A save sends every key once the user changed one: the server replaces
  // the schedule's keys as a whole
  const changedCredentials =
    current && hasChangedKeys(current, schedule)
      ? current.credentials
      : undefined;

  // Why a save that changes keys can't go yet
  function getSaveError() {
    if (!current || !changedCredentials) return undefined;
    if (pendingKeys.length > 0) return PENDING_KEYS_ERROR;
    const unpicked = getUnpickedFields(current, requiredFields);
    if (unpicked.length === 0) return undefined;
    return getUnpickedFieldsError(
      unpicked.map((field) =>
        getFieldLabel(
          schedule.input_credentials?.[field]?.provider ??
            current.fieldsToPick[field] ??
            properties[field]?.credentials_provider?.[0] ??
            field,
        ),
      ),
    );
  }

  return {
    showsKeys:
      Boolean(agent) &&
      (fields.length > 0 || version.isLoading || version.hasError),
    isLoading: !version.hasError && (version.isLoading || !current),
    hasVersionError: version.hasError,
    isRetryingVersion: version.isRetrying,
    retryVersion: version.retry,
    credentialFields: Object.entries(properties),
    requiredCredentials: new Set(requiredFields),
    credentials: current?.credentials ?? {},
    deletedKeys: current?.deletedKeys ?? [],
    pendingKeys,
    fieldsToPick: current?.fieldsToPick ?? {},
    clearedFields: current ? getClearedFields(current, fields) : [],
    changedCredentials,
    saveError: getSaveError(),
    handleChange,
    handlePickerChange,
    handleTakePickerKeys,
    start,
  };
}

// The schedule's keys that are gone. The page read the user's keys when it
// loaded, so one saved since, in another tab, isn't among them: the keys are
// read again first. The ones the page didn't have join its list, so the
// pickers offer them.
async function findDeletedKeys(
  schedule: GraphExecutionJobInfo,
  allProviders: CredentialsProvidersContextType,
  credentialsActions: CredentialsActions,
) {
  const credentials = schedule.input_credentials ?? null;
  const missing = getDeletedKeys(credentials, allProviders);
  if (missing.length === 0) return missing;
  const saved = await readSavedKeys();
  // Unconfirmed, a key the page doesn't list still shows as missing: its
  // picker would let go of it
  if (!saved) return missing;
  const listed = new Set(getSavedKeys(allProviders)?.map(({ id }) => id));
  const unlisted = saved.filter(({ id }) => !listed.has(id));
  for (const key of unlisted) credentialsActions?.upsert(key.provider, key);
  if (unlisted.length > 0) credentialsActions?.reload();
  return checkDeletedKeys(missing, credentials, saved);
}

async function readSavedKeys() {
  try {
    return okData(await getV1ListCredentials()) ?? null;
  } catch {
    return null;
  }
}

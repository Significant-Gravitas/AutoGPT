"use client";

import type { CredentialsMetaInput } from "@/app/api/__generated__/models/credentialsMetaInput";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { CredentialFieldSchema } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/node-credentials";
import {
  CredentialsActionsContext,
  CredentialsLoadFailedContext,
  CredentialsProvidersContext,
  type CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { useContext, useEffect, useRef, useState } from "react";
import {
  checkDeletedKeys,
  getDeletedKeys,
  getSavedKeys,
  readSavedKeys,
} from "../../../shared/deleted-keys";
import { useVersionAgent } from "../../../shared/useVersionAgent";
import {
  getClearedFields,
  getKeysFingerprint,
  hasChangedKeys,
  type ScheduleKeysForm,
  setPickerKey,
  setUserKey,
  startScheduleKeysForm,
  takePickerKeys,
} from "./schedule-keys";
import { getKeysSaveError, getPendingKeys } from "./schedule-keys-notices";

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
  const savedKeysFailed = useContext(CredentialsLoadFailedContext);
  const [form, setForm] = useState<ScheduleKeysForm | null>(null);
  // An expert's schedule can only run on keys the user gave the expert, which
  // the pickers don't know, so the dialog leaves its keys alone
  const keysAgent = schedule.expert_id ? undefined : agent;
  const version = useVersionAgent({
    agent: keysAgent,
    source: schedule,
    enabled: isOpen,
  });
  const schema = version.versionAgent?.credentials_input_schema;
  const properties = (schema?.properties ?? {}) as Record<
    string,
    CredentialFieldSchema
  >;
  const fields = Object.keys(properties);
  const requiredFields = (schema?.required as string[] | undefined) ?? [];
  const isStarted = form?.scheduleId === schedule.id;
  const current = isStarted ? form : null;
  // The saved keys couldn't be read: by the page, so no field can show its
  // key, or again by the dialog, so it can't tell a deleted key from one the
  // page hasn't seen. Either way no key may change.
  const hasSavedKeysError =
    Boolean(keysAgent) &&
    ((!allProviders && savedKeysFailed) || Boolean(current?.keysUnread));

  // The check reads the schedule from here, so a refetch that leaves its keys
  // as they were doesn't start it again
  const latestSchedule = useRef(schedule);
  useEffect(() => {
    latestSchedule.current = schedule;
  });
  const keysFingerprint = getKeysFingerprint(schedule);

  // A key the page doesn't list is checked with the server before the form
  // shows it as deleted. The keys that read finds and the page didn't list
  // join it in the same render as the form, so the effect doesn't run again.
  useEffect(() => {
    if (!keysAgent || !isOpen || isStarted || !allProviders) return;
    const checked = latestSchedule.current;
    let isLatest = true;
    void findDeletedKeys(checked, allProviders).then(
      ({ deletedKeys, unlistedKeys, keysUnread }) => {
        if (!isLatest) return;
        for (const key of unlistedKeys) {
          credentialsActions?.upsert(key.provider, key);
        }
        setForm(startScheduleKeysForm(checked, deletedKeys, keysUnread));
      },
    );
    return () => {
      isLatest = false;
    };
  }, [
    allProviders,
    credentialsActions,
    isOpen,
    isStarted,
    keysAgent,
    keysFingerprint,
    schedule.id,
  ]);

  // As the dialog opens the keys start again from the schedule, at once when
  // the page lists every one of them
  function start() {
    const missing = allProviders
      ? getDeletedKeys(schedule.input_credentials ?? null, allProviders)
      : null;
    setForm(missing?.length === 0 ? startScheduleKeysForm(schedule, []) : null);
  }

  function update(change: (keysForm: ScheduleKeysForm) => ScheduleKeysForm) {
    setForm((keysForm) => keysForm && change(keysForm));
  }

  function handleChange(field: string, key?: CredentialsMetaInput) {
    update((keysForm) => setUserKey(keysForm, field, key));
  }

  function handlePickerChange(field: string, key?: CredentialsMetaInput) {
    update((keysForm) => setPickerKey(keysForm, field, key, schedule));
  }

  function handleTakePickerKeys() {
    update(takePickerKeys);
  }

  // The page's own read is the provider's to repeat; the dialog's starts again
  // with the form
  function handleRetrySavedKeys() {
    if (allProviders) setForm(null);
    else credentialsActions?.reload();
  }

  // A save sends every key once the user changed one: the server replaces
  // the schedule's keys as a whole. Never while the keys couldn't be read
  // again: the map could drop a key the schedule still holds.
  const changedCredentials =
    current && !current.keysUnread && hasChangedKeys(current, schedule)
      ? current.credentials
      : undefined;

  return {
    showsKeys:
      Boolean(keysAgent) &&
      (fields.length > 0 || version.isLoading || version.hasError),
    // Said only when the schedule has keys the dialog would otherwise show
    showsExpertNote:
      Boolean(agent && schedule.expert_id) &&
      Object.keys(schedule.input_credentials ?? {}).length > 0,
    isLoading:
      !version.hasError &&
      !hasSavedKeysError &&
      (version.isLoading || !current),
    hasVersionError: version.hasError,
    isRetryingVersion: version.isRetrying,
    retryVersion: version.retry,
    hasSavedKeysError,
    canRetrySavedKeys: Boolean(allProviders) || credentialsActions !== null,
    credentialFields: Object.entries(properties),
    requiredCredentials: new Set(requiredFields),
    credentials: current?.credentials ?? {},
    deletedKeys: current?.deletedKeys ?? [],
    pendingKeys: current
      ? getPendingKeys(current, schedule, getSavedKeys(allProviders) ?? [])
      : [],
    fieldsToPick: current?.fieldsToPick ?? {},
    clearedFields: current ? getClearedFields(current, fields) : [],
    changedCredentials,
    // Why a save that changes keys can't go yet
    saveError:
      current && changedCredentials
        ? getKeysSaveError(current, schedule, properties, requiredFields)
        : undefined,
    handleChange,
    handlePickerChange,
    handleTakePickerKeys,
    handleRetrySavedKeys,
    start,
  };
}

// The schedule's keys that are gone. The page read the user's keys when it
// loaded, so one saved since, in another tab, isn't among them: the keys are
// read again first, and the ones the page doesn't list come back to join it.
async function findDeletedKeys(
  schedule: GraphExecutionJobInfo,
  allProviders: CredentialsProvidersContextType,
) {
  const credentials = schedule.input_credentials ?? null;
  const missing = getDeletedKeys(credentials, allProviders);
  if (missing.length === 0) {
    return { deletedKeys: missing, unlistedKeys: [], keysUnread: false };
  }
  const saved = await readSavedKeys();
  // Unread, a key the page doesn't list may still exist: the form keeps every
  // key and lets none change, rather than call one deleted
  if (!saved) return { deletedKeys: [], unlistedKeys: [], keysUnread: true };
  const listed = new Set(getSavedKeys(allProviders)?.map(({ id }) => id));
  return {
    deletedKeys: checkDeletedKeys(missing, credentials, saved),
    unlistedKeys: saved.filter(({ id }) => !listed.has(id)),
    keysUnread: false,
  };
}

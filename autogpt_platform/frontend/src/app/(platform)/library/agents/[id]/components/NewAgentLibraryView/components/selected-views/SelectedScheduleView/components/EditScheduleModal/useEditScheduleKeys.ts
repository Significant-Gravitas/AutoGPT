"use client";

import { getV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaInput } from "@/app/api/__generated__/models/credentialsMetaInput";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import type { CredentialFieldSchema } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/node-credentials";
import {
  CredentialsActionsContext,
  CredentialsLoadFailedContext,
  CredentialsProvidersContext,
  type CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { useContext, useEffect, useState } from "react";
import {
  checkDeletedKeys,
  getDeletedKeys,
  getSavedKeys,
} from "../../../shared/deleted-keys";
import { useVersionAgent } from "../../../shared/useVersionAgent";
import {
  getClearedFields,
  getKeysSaveError,
  getPendingKeys,
  hasChangedKeys,
  type ScheduleKeysForm,
  setPickerKey,
  setUserKey,
  startScheduleKeysForm,
  takePickerKeys,
} from "./schedule-keys";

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
  // The saved keys couldn't be read, so no field can show its key
  const hasSavedKeysError =
    Boolean(keysAgent) && !allProviders && savedKeysFailed;

  // A key the page doesn't list is checked with the server before the form
  // shows it as deleted. The keys that read finds and the page didn't list
  // join it in the same render as the form, so the effect doesn't run again.
  useEffect(() => {
    if (!keysAgent || !isOpen || isStarted || !allProviders) return;
    let isLatest = true;
    void findDeletedKeys(schedule, allProviders).then(
      ({ deletedKeys, unlistedKeys }) => {
        if (!isLatest) return;
        for (const key of unlistedKeys) {
          credentialsActions?.upsert(key.provider, key);
        }
        setForm(startScheduleKeysForm(schedule, deletedKeys));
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
    schedule,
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

  function handleRetrySavedKeys() {
    credentialsActions?.reload();
  }

  const current = isStarted ? form : null;
  // A save sends every key once the user changed one: the server replaces
  // the schedule's keys as a whole
  const changedCredentials =
    current && hasChangedKeys(current, schedule)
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
    canRetrySavedKeys: credentialsActions !== null,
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
  if (missing.length === 0) return { deletedKeys: missing, unlistedKeys: [] };
  const saved = await readSavedKeys();
  // Unconfirmed, a key the page doesn't list still shows as missing: its
  // picker would let go of it
  if (!saved) return { deletedKeys: missing, unlistedKeys: [] };
  const listed = new Set(getSavedKeys(allProviders)?.map(({ id }) => id));
  return {
    deletedKeys: checkDeletedKeys(missing, credentials, saved),
    unlistedKeys: saved.filter(({ id }) => !listed.has(id)),
  };
}

async function readSavedKeys() {
  try {
    return okData(await getV1ListCredentials()) ?? null;
  } catch {
    return null;
  }
}

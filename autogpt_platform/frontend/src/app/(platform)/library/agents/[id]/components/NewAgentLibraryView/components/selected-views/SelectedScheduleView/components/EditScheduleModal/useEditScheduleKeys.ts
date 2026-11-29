"use client";

import { getV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaInput } from "@/app/api/__generated__/models/credentialsMetaInput";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import {
  CredentialsActionsContext,
  CredentialsProvidersContext,
  type CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { type ContextType, useContext, useEffect, useState } from "react";
import {
  type DeletedKey,
  getDeletedKeys,
} from "../../../SelectedRunView/components/SelectedRunActions/helpers";
import { useRunVersionAgent } from "../../../SelectedRunView/components/SelectedRunActions/useRunVersionAgent";
import {
  getClearedFields,
  getUnpickedKeys,
  hasChangedKeys,
  type ScheduleKeysForm,
  setScheduleKey,
  startScheduleKeysForm,
} from "./helpers";

type CredentialsActions = ContextType<typeof CredentialsActionsContext>;

interface Args {
  /** The library's workflow. Without it the dialog leaves the keys alone. */
  agent?: LibraryAgent;
  schedule: GraphExecutionJobInfo;
  isOpen: boolean;
}

/**
 * The keys a schedule runs with, as Edit Schedule shows them: the fields of
 * the workflow version it runs, on its keys. A deleted key's field is left
 * for the user to pick another, and no empty field is filled for them.
 */
export function useEditScheduleKeys({ agent, schedule, isOpen }: Args) {
  const allProviders = useContext(CredentialsProvidersContext);
  const credentialsActions = useContext(CredentialsActionsContext);
  const [form, setForm] = useState<ScheduleKeysForm | null>(null);
  const version = useRunVersionAgent({ agent, run: schedule, enabled: isOpen });
  const schema = version.runAgent?.credentials_input_schema;
  const properties = (schema?.properties ?? {}) as Record<string, unknown>;
  const fields = Object.keys(properties);
  const requiredFields = (schema?.required as string[] | undefined) ?? [];
  const isStarted = form?.scheduleID === schedule.id;
  const showsKeys =
    Boolean(agent) &&
    (fields.length > 0 || version.isLoading || version.hasError);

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

  function handleChange(field: string, key?: CredentialsMetaInput) {
    setForm((current) => current && setScheduleKey(current, field, key));
  }

  const current = isStarted ? form : null;
  return {
    showsKeys,
    isLoading: !version.hasError && (version.isLoading || !current),
    hasVersionError: version.hasError,
    isRetryingVersion: version.isRetrying,
    retryVersion: version.retry,
    credentialFields: Object.entries(properties),
    requiredCredentials: new Set(requiredFields),
    credentials: current?.credentials ?? {},
    deletedKeys: current?.deletedKeys ?? [],
    fieldsToPick: current?.fieldsToPick ?? {},
    clearedFields: current ? getClearedFields(current, fields) : [],
    unpickedKeys: current ? getUnpickedKeys(current, requiredFields) : [],
    // A save sends every key once the user changed one: the server replaces
    // the schedule's keys as a whole
    changedCredentials:
      current && hasChangedKeys(current, schedule)
        ? current.credentials
        : undefined,
    handleChange,
    start,
  };
}

// The schedule's keys that are gone. The page read the user's keys when it
// loaded, so one saved since, in another tab, isn't among them: the keys are
// read again first, and a key found then joins the page's list, which its
// picker shows it from.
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
  // picker would let go of it and could take another in its place
  if (!saved) return missing;
  const deleted: DeletedKey[] = [];
  for (const missingKey of missing) {
    const id = credentials?.[missingKey.field]?.id;
    const key = saved.find((savedKey) => savedKey.id === id);
    if (key) credentialsActions?.upsert(key.provider, key);
    else deleted.push(missingKey);
  }
  credentialsActions?.reload();
  return deleted;
}

async function readSavedKeys() {
  try {
    return okData(await getV1ListCredentials()) ?? null;
  } catch {
    return null;
  }
}

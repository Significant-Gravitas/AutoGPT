import type { CredentialsMetaInput } from "@/app/api/__generated__/models/credentialsMetaInput";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { toDisplayName } from "@/providers/agent-credentials/helper";
import {
  countDeletedKeys,
  type DeletedKey,
  formatNameList,
  getDeletedKeyNames,
  isPlatformKey,
  type SavedKey,
} from "../../../shared/deleted-keys";
import {
  hasChangedKeys,
  isUpToDate,
  type ScheduleKeysForm,
} from "./schedule-keys";

/** A picker's own change, as the dialog lists it. */
export interface PendingKey {
  field: string;
  /** The field, the key it shows, and the key the schedule runs with. */
  text: string;
}

export const PENDING_KEYS_ERROR =
  "To save a key change, use the keys shown above or pick other keys.";
export const KEYS_MOVED_ERROR =
  "This schedule's keys just changed. Check them above, then save again.";
export const KEYS_UNREAD_ERROR =
  "Try again above to save your key change, or cancel to leave the keys as they are.";
export const KEYS_VERSION_ERROR =
  "Your key change can't be saved until this schedule's keys load. Save again once they show, or cancel to leave the keys as they are.";

/** The key fields of the version the schedule runs, once it's read. */
interface KeysSchema {
  fields: Record<string, { credentials_provider?: string[] }>;
  requiredFields: string[];
}

/**
 * What a save sends as the schedule's keys, or why it can't go. Keys go only
 * once the user changed one, and then all of them: the server replaces the
 * schedule's keys as a whole.
 */
export function getKeysSave(
  form: ScheduleKeysForm | null,
  schedule: GraphExecutionJobInfo,
  schema: KeysSchema | null,
): { credentials?: ScheduleKeysForm["credentials"]; error?: string } {
  if (!form || !hasChangedKeys(form, schedule)) return {};
  // Without the version's fields, a required one could go out without a key
  if (!schema) return { error: KEYS_VERSION_ERROR };
  // Unread, the keys could leave out one the schedule still holds
  if (form.keysUnread) return { error: KEYS_UNREAD_ERROR };
  // Until the form follows the schedule's new keys, it shows the old ones
  if (!isUpToDate(form, schedule)) return { error: KEYS_MOVED_ERROR };
  const error = getKeysSaveError(
    form,
    schedule,
    schema.fields,
    schema.requiredFields,
  );
  return error ? { error } : { credentials: form.credentials };
}

/** Why a save that changes keys can't go yet, if it can't. */
function getKeysSaveError(
  form: ScheduleKeysForm,
  schedule: GraphExecutionJobInfo,
  fields: Record<string, { credentials_provider?: string[] }>,
  requiredFields: string[],
) {
  if (form.pickerFields.length > 0) return PENDING_KEYS_ERROR;
  const unpicked = getUnpickedFields(form, requiredFields);
  if (unpicked.length === 0) return undefined;
  return getUnpickedFieldsError(
    unpicked.map((field) =>
      getFieldLabel(
        schedule.input_credentials?.[field]?.provider ??
          form.fieldsToPick[field] ??
          fields[field]?.credentials_provider?.[0] ??
          field,
      ),
    ),
  );
}

/** The required fields the form shows without a key. */
function getUnpickedFields(form: ScheduleKeysForm, requiredFields: string[]) {
  return requiredFields.filter((field) => !form.credentials[field]);
}

export function getPendingKeys(
  form: ScheduleKeysForm,
  schedule: GraphExecutionJobInfo,
  savedKeys: SavedKey[],
): PendingKey[] {
  return form.pickerFields.map((field) => {
    const shown = form.credentials[field];
    const stored = schedule.input_credentials?.[field];
    const provider = shown?.provider ?? stored?.provider ?? field;
    return {
      field,
      text: `${getFieldLabel(provider)}: ${nameKey(shown, savedKeys)} instead of ${nameKey(stored, savedKeys)}`,
    };
  });
}

// The platform's key goes by what it is, any other by its title, which a key
// the user's list no longer has still keeps
function nameKey(key: CredentialsMetaInput | undefined, savedKeys: SavedKey[]) {
  if (!key) return "no key";
  if (isPlatformKey(key, savedKeys)) return "the platform's key";
  return key.title || key.id;
}

/** How a field is named, as its picker titles it. */
function getFieldLabel(provider: string) {
  return `${toDisplayName(provider)} credentials`;
}

/**
 * Names the deleted keys and the fields left to pick a key for. Keys are
 * counted by id: two can share a name, and several fields one key.
 */
export function getDeletedKeysNotice(
  deletedKeys: DeletedKey[],
  fieldsToPick: Record<string, string>,
) {
  const names = formatNameList(getDeletedKeyNames(deletedKeys));
  const fields = formatNameList([
    ...new Set(
      deletedKeys.map(({ field }) =>
        getFieldLabel(fieldsToPick[field] ?? field),
      ),
    ),
  ]);
  return countDeletedKeys(deletedKeys) === 1
    ? `A key this schedule uses was deleted: ${names}. Choose another key for ${fields} below.`
    : `Keys this schedule uses were deleted: ${names}. Choose other keys for ${fields} below.`;
}

function getUnpickedFieldsError(labels: string[]) {
  return `Choose a key for ${formatNameList([...new Set(labels)])}.`;
}

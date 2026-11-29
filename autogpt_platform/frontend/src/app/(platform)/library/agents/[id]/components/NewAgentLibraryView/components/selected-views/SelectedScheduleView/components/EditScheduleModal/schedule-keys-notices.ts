import type { CredentialsMetaInput } from "@/app/api/__generated__/models/credentialsMetaInput";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { toDisplayName } from "@/providers/agent-credentials/helper";
import {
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

/**
 * What a save sends as the schedule's keys, or why it can't go. Keys go only
 * once the user changed one, and then all of them: the server replaces the
 * schedule's keys as a whole.
 */
export function getKeysSave(
  form: ScheduleKeysForm | null,
  schedule: GraphExecutionJobInfo,
  fields: Record<string, { credentials_provider?: string[] }>,
  requiredFields: string[],
): { credentials?: ScheduleKeysForm["credentials"]; error?: string } {
  if (!form || !hasChangedKeys(form, schedule)) return {};
  // Unread, the keys could leave out one the schedule still holds
  if (form.keysUnread) return { error: KEYS_UNREAD_ERROR };
  // Until the form follows the schedule's new keys, it shows the old ones
  if (!isUpToDate(form, schedule)) return { error: KEYS_MOVED_ERROR };
  const error = getKeysSaveError(form, schedule, fields, requiredFields);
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

export function getDeletedKeysNotice(deletedKeys: DeletedKey[]) {
  const names = getDeletedKeyNames(deletedKeys);
  return names.length === 1
    ? `A key this schedule uses was deleted: ${formatNameList(names)}. Choose another key for it below.`
    : `Keys this schedule uses were deleted: ${formatNameList(names)}. Choose other keys for them below.`;
}

function getUnpickedFieldsError(labels: string[]) {
  return `Choose a key for ${formatNameList([...new Set(labels)])}.`;
}

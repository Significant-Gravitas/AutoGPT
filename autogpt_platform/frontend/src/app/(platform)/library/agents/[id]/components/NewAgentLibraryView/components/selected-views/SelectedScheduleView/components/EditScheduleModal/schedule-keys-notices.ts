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
import type { ScheduleKeysForm } from "./schedule-keys";

/** A picker's own change, as the dialog lists it. */
export interface PendingKey {
  field: string;
  /** The field, the key it shows, and the key the schedule runs with. */
  text: string;
}

const PENDING_KEYS_ERROR =
  "To save a key change, use the keys shown above or pick other keys.";

/** Why a save that changes keys can't go yet, if it can't. */
export function getKeysSaveError(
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

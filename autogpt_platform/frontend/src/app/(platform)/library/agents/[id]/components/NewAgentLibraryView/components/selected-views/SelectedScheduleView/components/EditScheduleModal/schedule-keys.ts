import type { CredentialsMetaInput } from "@/app/api/__generated__/models/credentialsMetaInput";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { DeletedKey } from "../../../shared/deleted-keys";

type Keys = Record<string, CredentialsMetaInput>;

/** The keys the dialog shows for a schedule, and who changed them. */
export interface ScheduleKeysForm {
  scheduleId: string;
  deletedKeys: DeletedKey[];
  /** What the fields show: the schedule's keys that still exist, then the
   *  user's picks and the pickers' own changes. */
  credentials: Keys;
  /** The deleted keys' fields, left for the user to pick a key for, each
   *  with the provider of the key it had. */
  fieldsToPick: Record<string, string>;
  /** Fields the user set, to a key or to none. */
  userFields: string[];
  /** Fields a picker moved off the schedule's key by itself. The change waits
   *  for the user to take it, or to set the field. */
  pickerFields: string[];
  /** The user's keys couldn't be read again to tell a deleted key from one
   *  the page hasn't seen, so no key may change: the form keeps them all. */
  keysUnread: boolean;
}

/** The schedule's keys as the dialog starts: a deleted one is left to pick. */
export function startScheduleKeysForm(
  schedule: GraphExecutionJobInfo,
  deletedKeys: DeletedKey[],
  keysUnread = false,
): ScheduleKeysForm {
  const deletedFields = new Set(deletedKeys.map(({ field }) => field));
  const keys = Object.entries(schedule.input_credentials ?? {});
  return {
    scheduleId: schedule.id,
    deletedKeys,
    credentials: Object.fromEntries(
      keys.filter(([field]) => !deletedFields.has(field)),
    ),
    fieldsToPick: Object.fromEntries(
      keys
        .filter(([field]) => deletedFields.has(field))
        .map(([field, key]) => [field, key.provider]),
    ),
    userFields: [],
    pickerFields: [],
    keysUnread,
  };
}

/** What the schedule's keys are, by field, as one string an effect can watch. */
export function getKeysFingerprint(schedule: GraphExecutionJobInfo) {
  return Object.entries(schedule.input_credentials ?? {})
    .map(([field, key]) => `${field}=${key.id}`)
    .sort()
    .join("&");
}

/** The user set a field, to a key or to none. */
export function setUserKey(
  form: ScheduleKeysForm,
  field: string,
  key: CredentialsMetaInput | undefined,
): ScheduleKeysForm {
  return {
    ...form,
    credentials: withKey(form.credentials, field, key),
    userFields: addField(form.userFields, field),
    pickerFields: form.pickerFields.filter((name) => name !== field),
  };
}

/** A picker moved a field by itself: shown, but not the user's change. */
export function setPickerKey(
  form: ScheduleKeysForm,
  field: string,
  key: CredentialsMetaInput | undefined,
  schedule: GraphExecutionJobInfo,
): ScheduleKeysForm {
  const isChange = key?.id !== schedule.input_credentials?.[field]?.id;
  const pickerFields = form.pickerFields.filter((name) => name !== field);
  return {
    ...form,
    credentials: withKey(form.credentials, field, key),
    userFields: form.userFields.filter((name) => name !== field),
    pickerFields: isChange ? [...pickerFields, field] : pickerFields,
  };
}

/** The user takes the keys the pickers moved to. */
export function takePickerKeys(form: ScheduleKeysForm): ScheduleKeysForm {
  return {
    ...form,
    userFields: form.pickerFields.reduce(addField, form.userFields),
    pickerFields: [],
  };
}

/** Whether the user moved a field off the key the schedule runs with. */
export function hasChangedKeys(
  form: ScheduleKeysForm,
  schedule: GraphExecutionJobInfo,
) {
  const stored = schedule.input_credentials ?? {};
  return form.userFields.some(
    (field) => form.credentials[field]?.id !== stored[field]?.id,
  );
}

// Nothing fills an empty field for the user: the schedule runs without its
// key, or the user set it to none. A deleted key's field is left to pick.
export function getClearedFields(form: ScheduleKeysForm, fields: string[]) {
  return fields.filter(
    (field) =>
      !form.credentials[field] && !Object.hasOwn(form.fieldsToPick, field),
  );
}

function withKey(keys: Keys, field: string, key?: CredentialsMetaInput) {
  const next = { ...keys };
  if (key) next[field] = key;
  else delete next[field];
  return next;
}

function addField(fields: string[], field: string) {
  return fields.includes(field) ? fields : [...fields, field];
}

import type { CredentialsMetaInput } from "@/app/api/__generated__/models/credentialsMetaInput";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { DeletedKey } from "../../../shared/deleted-keys";

type Keys = Record<string, CredentialsMetaInput>;

/** The keys the dialog shows for a schedule, and who changed them. */
export interface ScheduleKeysForm {
  scheduleId: string;
  /** The schedule's keys as the form last checked them, or null while they're
   *  to be checked again. When the schedule's keys move on, the form follows
   *  them. */
  baseKeys: Keys | null;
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
  const baseKeys = schedule.input_credentials ?? {};
  const keys = Object.entries(baseKeys);
  return {
    scheduleId: schedule.id,
    baseKeys,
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

/**
 * The form on the schedule's keys as they are now, checked as when the dialog
 * opens. The user's picks stay. A picker's own change stays while its field
 * still has the key it moved off; otherwise the field takes its new key.
 */
export function followScheduleKeys(
  form: ScheduleKeysForm,
  schedule: GraphExecutionJobInfo,
  deletedKeys: DeletedKey[],
  keysUnread = false,
): ScheduleKeysForm {
  const next = startScheduleKeysForm(schedule, deletedKeys, keysUnread);
  const stored = schedule.input_credentials ?? {};
  const pickerFields = form.pickerFields.filter(
    (field) =>
      form.baseKeys !== null &&
      form.baseKeys[field]?.id === stored[field]?.id &&
      !Object.hasOwn(next.fieldsToPick, field),
  );
  const credentials = [...form.userFields, ...pickerFields].reduce(
    (keys, field) => withKey(keys, field, form.credentials[field]),
    next.credentials,
  );
  return { ...next, credentials, userFields: form.userFields, pickerFields };
}

/** Whether the form was checked against the schedule's keys as they are now. */
export function isUpToDate(
  form: ScheduleKeysForm,
  schedule: GraphExecutionJobInfo,
) {
  return (
    form.baseKeys !== null &&
    fingerprint(form.baseKeys) === getKeysFingerprint(schedule)
  );
}

/** The form, to check the schedule's keys again. */
export function checkKeysAgain(form: ScheduleKeysForm): ScheduleKeysForm {
  return { ...form, baseKeys: null };
}

/** What the schedule's keys are, by field, as one string an effect can watch. */
export function getKeysFingerprint(schedule: GraphExecutionJobInfo) {
  return fingerprint(schedule.input_credentials ?? {});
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

function fingerprint(keys: Keys) {
  return Object.entries(keys)
    .map(([field, key]) => `${field}=${key.id}`)
    .sort()
    .join("&");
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

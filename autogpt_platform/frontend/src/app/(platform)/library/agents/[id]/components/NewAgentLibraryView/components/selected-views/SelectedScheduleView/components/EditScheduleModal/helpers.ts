import type { CredentialsMetaInput } from "@/app/api/__generated__/models/credentialsMetaInput";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { DeletedKey } from "../../../SelectedRunView/components/SelectedRunActions/helpers";

export const REPEAT_OPTIONS = [
  { value: "daily", label: "Daily" },
  { value: "weekly", label: "Weekly" },
];

export const DAY_ITEMS = [
  { value: "0", label: "Su" },
  { value: "1", label: "Mo" },
  { value: "2", label: "Tu" },
  { value: "3", label: "We" },
  { value: "4", label: "Th" },
  { value: "5", label: "Fr" },
  { value: "6", label: "Sa" },
];

export interface EditScheduleForm {
  name: string;
  // False when the cron is something this form can't express (hourly,
  // monthly, ranges, steps...). Saving then sends the name only, so the
  // schedule's timing is never rewritten into a daily or weekly one.
  canEditTiming: boolean;
  repeat: string;
  selectedDays: string[];
  time: string;
}

export function formFromSchedule(
  schedule: GraphExecutionJobInfo,
): EditScheduleForm {
  const timing = parseEditableCron(schedule.cron);
  return {
    name: schedule.name,
    canEditTiming: timing !== undefined,
    repeat: timing?.repeat ?? "daily",
    selectedDays: timing?.selectedDays ?? [],
    time: timing?.time ?? "00:00",
  };
}

export function buildCron(form: EditScheduleForm): string {
  const [hh, mm] = form.time.split(":");
  const minute = Number(mm || 0);
  const hour = Number(hh || 0);
  const days =
    form.repeat === "weekly"
      ? [...form.selectedDays].sort((a, b) => Number(a) - Number(b)).join(",")
      : "*";
  return `${minute} ${hour} * * ${days}`;
}

/** The keys the dialog shows for a schedule, and the user's changes to them. */
export interface ScheduleKeysForm {
  scheduleID: string;
  deletedKeys: DeletedKey[];
  /** The schedule's keys that still exist, then the ones the user picks. */
  credentials: Record<string, CredentialsMetaInput>;
  /** The deleted keys' fields, left for the user to pick a key for, each
   *  with the provider of the key it had. */
  fieldsToPick: Record<string, string>;
  /** Fields the user set, to a key or to none. */
  userFields: string[];
}

/** The schedule's keys as the dialog starts: a deleted one is left to pick. */
export function startScheduleKeysForm(
  schedule: GraphExecutionJobInfo,
  deletedKeys: DeletedKey[],
): ScheduleKeysForm {
  const deletedFields = new Set(deletedKeys.map(({ field }) => field));
  const keys = Object.entries(schedule.input_credentials ?? {});
  return {
    scheduleID: schedule.id,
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
  };
}

export function setScheduleKey(
  form: ScheduleKeysForm,
  field: string,
  key: CredentialsMetaInput | undefined,
): ScheduleKeysForm {
  const credentials = { ...form.credentials };
  if (key) credentials[field] = key;
  else delete credentials[field];
  const userFields = form.userFields.includes(field)
    ? form.userFields
    : [...form.userFields, field];
  return { ...form, credentials, userFields };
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

/** The deleted keys of required fields still left without one. */
export function getUnpickedKeys(
  form: ScheduleKeysForm,
  requiredFields: string[],
) {
  return form.deletedKeys.filter(
    ({ field }) => requiredFields.includes(field) && !form.credentials[field],
  );
}

export function getDeletedKeysNotice(deletedKeys: DeletedKey[]) {
  const names = getNames(deletedKeys);
  return names.length === 1
    ? `A key this schedule uses was deleted: ${formatList(names)}. Choose another key for it below.`
    : `Keys this schedule uses were deleted: ${formatList(names)}. Choose other keys for them below.`;
}

export function getUnpickedKeysError(unpickedKeys: DeletedKey[]) {
  return `Choose a key in place of ${formatList(getNames(unpickedKeys))}.`;
}

function getNames(keys: DeletedKey[]) {
  return [...new Set(keys.map(({ name }) => name))];
}

function formatList(names: string[]) {
  return new Intl.ListFormat("en", { type: "conjunction" }).format(names);
}

function parseEditableCron(cron: string) {
  const parts = cron.trim().split(/\s+/);
  if (parts.length !== 5) return undefined;
  const [minute, hour, dayOfMonth, month, dayOfWeek] = parts;
  if (!/^\d{1,2}$/.test(minute) || !/^\d{1,2}$/.test(hour)) return undefined;
  if (dayOfMonth !== "*" || month !== "*") return undefined;
  if (Number(minute) > 59 || Number(hour) > 23) return undefined;

  const time = `${hour.padStart(2, "0")}:${minute.padStart(2, "0")}`;
  if (dayOfWeek === "*") return { repeat: "daily", selectedDays: [], time };

  const days = dayOfWeek.split(",");
  if (!days.every((day) => /^[0-6]$/.test(day))) return undefined;
  return { repeat: "weekly", selectedDays: days, time };
}

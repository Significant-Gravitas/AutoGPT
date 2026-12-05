import { safeHumanizeCronExpression } from "@/lib/cron-expression-utils";
import { timeText } from "./timeHelpers";

// How often a repeating task runs, in words, from the crons its schedule
// runs on: "Every weekday at 9:00 AM". The common forms are said the way
// the rest of Home says times; anything else as the schedules page says it,
// or not at all.

const DAY_NAMES = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
];
const WEEKDAYS = [1, 2, 3, 4, 5];
/** Monday first, as a week reads. */
const WEEK_ORDER = [1, 2, 3, 4, 5, 6, 0];

/** A schedule with one cron, in words; its zone named when it isn't the
 *  person's own. Null when there is none, or no plain words for it. */
export function cadenceText(
  crons: string[] | undefined,
  timezone: string | null | undefined,
) {
  if (crons?.length !== 1) return null;
  const words = cronWords(crons[0]);
  if (!words) return null;
  const zone = foreignZone(timezone);
  return zone ? `${words}, ${zone} time` : words;
}

function cronWords(cron: string) {
  const fields = cron.trim().split(/\s+/);
  if (fields.length !== 5) return null;
  const [minute, hour, dayOfMonth, month, dayOfWeek] = fields;
  const time = clockTime(hour, minute);
  const days = dayOfMonth === "*" && month === "*" ? dayWords(dayOfWeek) : null;
  if (time && days) return `${days} at ${time}`;
  const words = safeHumanizeCronExpression(cron);
  return words.startsWith("Every") || words.startsWith("On day") ? words : null;
}

function clockTime(hour: string, minute: string) {
  if (!/^\d{1,2}$/.test(hour) || !/^\d{1,2}$/.test(minute)) return null;
  const [h, m] = [Number(hour), Number(minute)];
  if (h > 23 || m > 59) return null;
  return timeText(new Date(2000, 0, 1, h, m));
}

function dayWords(field: string) {
  const days = weekdaysOf(field);
  if (!days?.length) return null;
  if (days.length === 7) return "Every day";
  if (days.join() === WEEKDAYS.join()) return "Every weekday";
  const names = WEEK_ORDER.filter((day) => days.includes(day)).map(
    (day) => DAY_NAMES[day],
  );
  return `Every ${names.slice(0, -1).join(", ")}${names.length > 1 ? " and " : ""}${names[names.length - 1]}`;
}

/** The days a day-of-week field names, Sunday as 0: "*", a list, or one
 *  range ("1-5", "mon-fri"). Null for any other form. */
function weekdaysOf(field: string) {
  if (field === "*") return [0, 1, 2, 3, 4, 5, 6];
  const days = new Set<number>();
  for (const part of field.split(",")) {
    const [start, end, ...rest] = part.split("-").map(dayNumber);
    if (rest.length || start === null || end === null) return null;
    for (let day = start; day <= (end ?? start); day += 1) days.add(day % 7);
  }
  return [...days].sort((a, b) => a - b);
}

function dayNumber(text: string) {
  if (/^[0-7]$/.test(text)) return Number(text);
  const index = DAY_NAMES.findIndex(
    (name) => name.slice(0, 3).toLowerCase() === text.toLowerCase(),
  );
  return index < 0 ? null : index;
}

/** "New York" for a zone the person's browser isn't in. */
function foreignZone(timezone: string | null | undefined) {
  if (!timezone) return null;
  const own = Intl.DateTimeFormat().resolvedOptions().timeZone;
  if (timezone === own) return null;
  if (timezone === "UTC" || timezone === "Etc/UTC") return "UTC";
  return timezone.split("/").pop()?.replace(/_/g, " ") ?? null;
}

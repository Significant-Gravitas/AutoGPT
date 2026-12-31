import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { safeHumanizeCronExpression } from "@/lib/cron-expression-utils";
import { describeOnce, hasPassed } from "@/services/experts/routine-once";

const DAYS = [
  "Sundays",
  "Mondays",
  "Tuesdays",
  "Wednesdays",
  "Thursdays",
  "Fridays",
  "Saturdays",
];
// "Mondays, Wednesdays and Fridays", without a comma before the last.
const LIST = new Intl.ListFormat("en-GB");

interface RoutineTimes {
  crons: string[];
  timezone: string | null;
  run_at: Date | string | null;
  stopped_by?: TeamExpertRoutine["stopped_by"];
}

/** "Weekdays at 9:00 AM", "Once, on Dec 31 at 9:00 AM". The time zone
 *  stands behind it when it isn't the reader's. */
export function describeTimes(
  { crons, timezone, run_at, stopped_by }: RoutineTimes,
  readerTimezone: string,
  now = new Date(),
) {
  if (run_at) {
    const at = new Date(run_at);
    // Only one that nobody is responsible for has surely missed it. Of any other
    // it isn't known here whether it ran.
    const wasMissed = Boolean(stopped_by) && hasPassed(at, now);
    return describeOnce(at, { now, wasMissed, timeZone: readerTimezone });
  }
  const times = LIST.format(crons.map(describeCron));
  const isElsewhere = timezone !== null && timezone !== readerTimezone;
  return isElsewhere ? `${times} (${timezone})` : times;
}

// What a routine repeats at is mostly a time on some days of the week. The rest
// is said as the app says a schedule elsewhere.
function describeCron(cron: string) {
  const [minute, hour, dayOfMonth, month, dayOfWeek] = cron.trim().split(/\s+/);
  const days = describeDays(dayOfWeek);
  const isWeekly = dayOfMonth === "*" && month === "*" && days !== null;
  if (!isWeekly || !/^\d+$/.test(hour) || !/^(\d+|H)$/.test(minute)) {
    const words = safeHumanizeCronExpression(cron.replace(/^H /, "0 "));
    return minute === "H" ? words.replace(AT_FULL_HOURS, sayWindows) : words;
  }
  return minute === "H"
    ? `${days}, ${sayWindow(+hour)}`
    : `${days} at ${sayHour(+hour, true, +minute)}`;
}

// " at 09:00", " at 09:00 and 15:00", as the app says a schedule.
const AT_FULL_HOURS = / at \d{1,2}:00(?:(?:, | and |, and )\d{1,2}:00)*/;

function sayWindows(times: string) {
  const hours = times.match(/\d+(?=:00)/g) ?? [];
  return `, ${LIST.format(hours.map((hour) => sayWindow(+hour)))}`;
}

// "H": any minute of that hour, picked when the routine is switched on.
function sayWindow(hour: number) {
  // The half of the day is said once, unless the window goes over noon or
  // midnight.
  const isOverHalf = hour % 12 === 11;
  return `between ${sayHour(hour, isOverHalf)} and ${sayHour(hour + 1)}`;
}

function describeDays(field: string | undefined) {
  if (field === "*") return "Every day";
  if (!field || !/^[0-7](-[0-7])?(,[0-7](-[0-7])?)*$/.test(field)) return null;
  const days = new Set(
    field.split(",").flatMap((part) => {
      const [from, to = from] = part.split("-").map(Number);
      // "6-1" goes over the end of the week.
      const length = to < from ? to - from + 8 : to - from + 1;
      return Array.from({ length }, (_, i) => (from + i) % 7);
    }),
  );
  if (days.size === 7) return "Every day";
  if (days.size === 5 && !days.has(0) && !days.has(6)) return "Weekdays";
  if (days.size === 2 && days.has(0) && days.has(6)) return "Weekends";
  // Weeks start on Monday here, so Sunday is said last.
  const named = [1, 2, 3, 4, 5, 6, 0].filter((day) => days.has(day));
  return named.length > 0 ? LIST.format(named.map((day) => DAYS[day])) : null;
}

function sayHour(hour: number, hasHalf = true, minute = 0) {
  const clock = `${hour % 12 || 12}:${String(minute).padStart(2, "0")}`;
  return hasHalf ? `${clock} ${hour % 24 < 12 ? "AM" : "PM"}` : clock;
}

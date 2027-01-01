import {
  expandCronHours,
  safeHumanizeCronExpression,
} from "@/lib/cron-expression-utils";
import { describeOnce } from "@/services/experts/routine-once";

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
  ran_at?: Date | string | null;
}

/** "Weekdays at 9:00 AM", "Once, on Dec 31 at 9:00 AM". The time zone
 *  stands behind it when it isn't the reader's. */
export function describeTimes(
  { crons, timezone, run_at, ran_at }: RoutineTimes,
  readerTimezone: string,
  now = new Date(),
) {
  if (run_at) {
    return describeOnce(new Date(run_at), {
      now,
      hasRun: Boolean(ran_at),
      timeZone: readerTimezone,
    });
  }
  const times = LIST.format(crons.map(describeCron));
  const isElsewhere = timezone !== null && timezone !== readerTimezone;
  return isElsewhere ? `${times} (${timezone})` : times;
}

// What a routine repeats at is mostly a time on some days of the week. The rest
// is said as the app says a schedule elsewhere.
function describeCron(cron: string) {
  const [minute, hour, dayOfMonth, month, dayOfWeek] = cron.trim().split(/\s+/);
  const isOpen = minute === "H";
  const days = describeDays(dayOfWeek);
  const isWeekly = dayOfMonth === "*" && month === "*" && days !== null;
  if (isWeekly && (isOpen || /^\d+$/.test(minute))) {
    if (/^\d+$/.test(hour)) {
      return isOpen
        ? `${days}, ${sayWindow(+hour)}`
        : `${days} at ${sayHour(+hour, true, +minute)}`;
    }
    const steps = describeSteps(hour, isOpen ? null : +minute);
    if (steps) {
      return days === "Every day"
        ? steps.charAt(0).toUpperCase() + steps.slice(1)
        : `${days}, ${steps}`;
    }
  }
  const words = safeHumanizeCronExpression(cron.trim().replace(/^H /, "0 "));
  // Neither the app's own fallbacks nor the 0, which nobody chose.
  if (
    /^(Cron Expression|Scheduled$)/.test(words) ||
    isUnevenOverDay(words, hour)
  ) {
    return `On its own schedule (${cron})`;
  }
  return isOpen ? words.replace(AT_FULL_HOURS, sayWindows) : words;
}

// "Every 13 hours" is said of 0:00 and 13:00 too, and "Every 2,20 hours" of a
// list. Only hours at that distance all day long are what it says.
function isUnevenOverDay(words: string, field: string) {
  const said = words.match(/^Every (\S+) hours$/);
  if (!said) return false;
  const step = Number(said[1]);
  const hours = expandCronHours(field) ?? [];
  return (
    hours.length * step !== 24 || hours.some((hour, i) => hour !== i * step)
  );
}

// "every 2 hours from 9:00 AM to 5:00 PM", for hours that follow each other at
// the same distance. "To" is the last run. "Between" is a stretch: without a
// minute any one of the hour may be picked, so the last run may start until an
// hour later.
function describeSteps(field: string, minute: number | null) {
  const hours = expandCronHours(field);
  if (!hours || hours.length < 3) return null;
  const step = hours[1] - hours[0];
  if (hours.some((hour, i) => hour !== hours[0] + i * step)) return null;
  const every = step === 1 ? "every hour" : `every ${step} hours`;
  const [first, last] = [hours[0], hours[hours.length - 1]];
  const isAllDay = first === 0 && last + step === 24;
  if (isAllDay) return minute ? null : every;
  return minute === null
    ? `${every} between ${saySpan(first, "and", last + 1)}`
    : `${every} from ${saySpan(first, "to", last, minute)}`;
}

// " at 09:00", " at 09:00 and 15:00", as the app says a schedule.
const AT_FULL_HOURS = / at \d{1,2}:00(?:(?:, | and |, and )\d{1,2}:00)*/;

function sayWindows(times: string) {
  const hours = times.match(/\d+(?=:00)/g) ?? [];
  return `, ${LIST.format(hours.map((hour) => sayWindow(+hour)))}`;
}

// "H": any minute of that hour, picked when the routine is switched on.
function sayWindow(hour: number) {
  return `between ${saySpan(hour, "and", hour + 1)}`;
}

// "9:00 and 10:00 AM", "11:00 AM to 5:00 PM": the half of the day once, when
// both share it.
function saySpan(from: number, word: "and" | "to", to: number, minute = 0) {
  const isOverHalf = Math.floor(from / 12) !== Math.floor(to / 12);
  return `${sayHour(from, isOverHalf, minute)} ${word} ${sayHour(to, true, minute)}`;
}

/** The days of the week that a field names, Sunday as 0, or null for what isn't a
 *  list of them. */
export function listDays(field: string | undefined) {
  if (!field || !/^[0-7](-[0-7])?(,[0-7](-[0-7])?)*$/.test(field)) return null;
  return new Set(
    field.split(",").flatMap((part) => {
      const [from, to = from] = part.split("-").map(Number);
      // "6-1" goes over the end of the week.
      const length = to < from ? to - from + 8 : to - from + 1;
      return Array.from({ length }, (_, i) => (from + i) % 7);
    }),
  );
}

function describeDays(field: string | undefined) {
  if (field === "*") return "Every day";
  const days = listDays(field);
  if (!days) return null;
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

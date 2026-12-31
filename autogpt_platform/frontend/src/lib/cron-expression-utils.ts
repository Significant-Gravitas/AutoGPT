export type CronFrequency =
  | "every minute"
  | "hourly"
  | "daily"
  | "weekly"
  | "monthly"
  | "yearly"
  | "custom";

export type CronExpressionParams =
  | { frequency: "every minute" }
  | {
      frequency: "hourly";
      minute: number;
    }
  | ((
      | {
          frequency: "daily";
        }
      | {
          frequency: "weekly";
          /** 0-based list of weekdays: 0 = Monday ... 6 = Sunday */
          days: number[];
        }
      | {
          frequency: "monthly";
          /** 1-based list of month days */
          days: number[];
        }
      | {
          frequency: "yearly";
          /** 1-based list of months (1-12) */
          months: number[];
        }
      | {
          frequency: "custom";
          customInterval: { unit: CustomIntervalUnit; value: number };
        }
    ) & {
      minute: number;
      hour: number;
    });

export type CustomIntervalUnit = "minutes" | "hours" | "days";

/**
 * Largest custom interval per unit. A cron step must be smaller than its
 * field's range (APScheduler rejects `*\/60` minutes, `*\/24` hours,
 * `*\/31` days), so 60 minutes and 24 hours are sent as hourly / daily
 * and days stop at 30.
 */
export const CUSTOM_INTERVAL_MAX: Record<CustomIntervalUnit, number> = {
  minutes: 60,
  hours: 24,
  days: 30,
};

export function parseCustomInterval(text: string): number {
  const digits = text.trim();
  return /^\d+$/.test(digits) ? Number(digits) : Number.NaN;
}

export function getCustomIntervalError(
  unit: CustomIntervalUnit,
  value: number,
): string | undefined {
  const max = CUSTOM_INTERVAL_MAX[unit];
  if (!Number.isInteger(value) || value < 1 || value > max) {
    return `Enter 1 to ${max} ${unit}`;
  }
  // Cron starts counting at minute zero again at the top of each hour.
  if (unit === "minutes" && 60 % value !== 0) {
    return "Use a number that divides 60, such as 10, 15, 20 or 30";
  }
}

export function makeCronExpression(params: CronExpressionParams): string {
  const frequency = params.frequency;

  if (frequency === "every minute") return "* * * * *";
  if (frequency === "hourly") return `${params.minute} * * * *`;
  if (frequency === "daily") return `${params.minute} ${params.hour} * * *`;
  if (frequency === "weekly") {
    const { minute, hour, days } = params;
    if (days.length === 0) return ""; // Return empty string for invalid weekly schedule
    const weekDaysExpr = days.toSorted((a, b) => a - b).join(",");
    return `${minute} ${hour} * * ${weekDaysExpr}`;
  }
  if (frequency === "monthly") {
    const { minute, hour, days } = params;
    if (days.length === 0) return ""; // Return empty string for invalid monthly schedule
    const monthDaysExpr = days.toSorted((a, b) => a - b).join(",");
    return `${minute} ${hour} ${monthDaysExpr} * *`;
  }
  if (frequency === "yearly") {
    const { minute, hour, months } = params;
    if (months.length === 0) return ""; // Return empty string for invalid yearly schedule
    const monthList = months.toSorted((a, b) => a - b).join(",");
    return `${minute} ${hour} 1 ${monthList} *`;
  }
  if (frequency === "custom") {
    const { minute, hour, customInterval } = params;
    const { unit, value } = customInterval;
    if (getCustomIntervalError(unit, value)) return "";
    if (unit === "minutes") {
      return value === 60 ? "0 * * * *" : `*/${value} * * * *`;
    } else if (unit === "hours") {
      return value === 24 ? "0 0 * * *" : `0 */${value} * * *`;
    } else {
      return `${minute} ${hour} */${value} * *`;
    }
  }

  return "";
}

export function humanizeCronExpression(cronExpression: string): string {
  const parts = cronExpression.trim().split(/\s+/);
  if (parts.length !== 5) {
    throw new Error("Invalid cron expression format.");
  }

  const [minute, hour, dayOfMonth, month, dayOfWeek] = parts;

  // A schedule can come from a workflow someone else published, so every
  // field is checked against its own range before anything is expanded.
  const expanded = parts
    .slice(0, FIELDS.length)
    .map((part, i) => expandCronField(part, FIELDS[i]));
  if (expanded.some((values) => values === null)) {
    return `Cron Expression: ${cronExpression}`;
  }
  const [minutes, hours, monthDays, months] = expanded as number[][];
  // "At 09:00, 17:00" can be said of a few times a day.
  const hasFewTimes = hours.length * minutes.length <= MOST_TIMES_NAMED;

  // Handle every minute
  if (cronExpression === "* * * * *") {
    return "Every minute";
  }

  // Handle minute steps (e.g., */5 * * * *)
  if (
    minute.includes("/") &&
    hour === "*" &&
    dayOfMonth === "*" &&
    month === "*" &&
    dayOfWeek === "*"
  ) {
    return describeMinuteStep(minutes) ?? `Cron Expression: ${cronExpression}`;
  }

  // Handle hour intervals (e.g., 30 * * * *)
  if (
    hour === "*" &&
    !minute.includes("/") &&
    dayOfMonth === "*" &&
    month === "*" &&
    dayOfWeek === "*"
  ) {
    return `Every hour at minute ${minute}`;
  }

  // Handle every N hours (e.g., 0 */2 * * *)
  if (
    hour.startsWith("*/") &&
    minute === "0" &&
    dayOfMonth === "*" &&
    month === "*" &&
    dayOfWeek === "*"
  ) {
    const interval = hour.substring(2);
    return `Every ${interval} hours`;
  }

  // Handle daily (e.g., 30 14 * * *)
  if (dayOfMonth === "*" && month === "*" && dayOfWeek === "*" && hasFewTimes) {
    return `Every day at ${formatTimes(hours, minutes)}`;
  }

  // Handle weekly (e.g., 30 14 * * 1,3,5)
  if (dayOfWeek !== "*" && dayOfMonth === "*" && month === "*" && hasFewTimes) {
    const days = getDayNames(dayOfWeek);
    if (days) return `Every ${days} at ${formatTimes(hours, minutes)}`;
  }

  // Handle custom hour intervals with other fields as * (e.g., every N hours)
  if (
    hour.includes("/") &&
    minute === "0" &&
    dayOfMonth === "*" &&
    month === "*" &&
    dayOfWeek === "*"
  ) {
    const interval = hour.split("/")[1];
    return `Every ${interval} hours`;
  }

  // Handle specific days with custom intervals (e.g., every N days)
  // This must come BEFORE the monthly check to avoid misinterpreting */N as monthly days
  if (
    dayOfMonth.startsWith("*/") &&
    month === "*" &&
    dayOfWeek === "*" &&
    hasFewTimes
  ) {
    const interval = dayOfMonth.substring(2);
    return `Every ${interval} days at ${formatTimes(hours, minutes)}`;
  }

  // Handle monthly (e.g., 30 14 1,15 * *)
  // Check that dayOfMonth doesn't start with */ to avoid matching day intervals
  if (
    dayOfMonth !== "*" &&
    !dayOfMonth.startsWith("*/") &&
    month === "*" &&
    dayOfWeek === "*" &&
    hasFewTimes
  ) {
    const dayList = monthDays.join(", ");
    return `On day ${dayList} of every month at ${formatTimes(hours, minutes)}`;
  }

  // Handle yearly schedules on the first day (e.g., 30 14 1 1,6,12 *)
  if (
    /^0*1$/.test(dayOfMonth) &&
    month !== "*" &&
    dayOfWeek === "*" &&
    hasFewTimes
  ) {
    const monthList = getMonthNames(months);
    return `Every year on the 1st day of ${monthList} at ${formatTimes(hours, minutes)}`;
  }

  return `Cron Expression: ${cronExpression}`;
}

export function safeHumanizeCronExpression(cronExpression: string): string {
  try {
    return humanizeCronExpression(cronExpression);
  } catch {
    return "Scheduled";
  }
}

const MOST_TIMES_NAMED = 4;
// Beyond this, the minutes of an hour are shown as the cron itself.
const MOST_MINUTES_NAMED = 12;

// A step that doesn't divide the hour starts again at its top, so an existing
// schedule with one is described by the minutes it runs at.
function describeMinuteStep(minutes: number[]): string | null {
  const step = 60 / minutes.length;
  if (minutes.every((value, i) => value === i * step)) {
    return step === 1 ? "Every minute" : `Every ${step} minutes`;
  }
  if (minutes.length > MOST_MINUTES_NAMED) return null;
  const positions = new Intl.ListFormat("en-US").format(
    minutes.map((value) => padZero(String(value))),
  );
  return `At ${minutes.length === 1 ? "minute" : "minutes"} ${positions} of every hour`;
}

function formatTimes(hours: number[], minutes: number[]): string {
  return hours
    .flatMap((hour) => minutes.map((minute) => formatTime(hour, minute)))
    .join(", ");
}

function formatTime(hour: number, minute: number): string {
  // Cron expressions are now stored in the schedule's timezone (not UTC)
  // So we just format the time as-is without conversion
  const formattedHour = padZero(String(hour));
  const formattedMinute = padZero(String(minute));
  return `${formattedHour}:${formattedMinute}`;
}

function padZero(value: string): string {
  return value.padStart(2, "0");
}

interface CronField {
  min: number;
  max: number;
}

// Minute, hour, day of month and month.
const FIELDS: CronField[] = [
  { min: 0, max: 59 },
  { min: 0, max: 23 },
  { min: 1, max: 31 },
  { min: 1, max: 12 },
];

function parseCronNumber(text: string, min: number, max: number) {
  if (!/^\d+$/.test(text)) return null;
  const value = Number(text);
  if (!Number.isSafeInteger(value) || value < min || value > max) return null;
  return value;
}

/** The hours a cron's hour field stands for, or null when it isn't valid. */
export function expandCronHours(field: string) {
  return expandCronField(field, FIELDS[1]);
}

/**
 * Expands one numeric cron field (`*`, `N`, `A-B`, any of them with `/STEP`,
 * joined by commas) into its sorted values, or returns null when the field
 * uses other syntax or leaves the field's range. Each part covers at most the
 * field's range and a field takes no more parts than it has values, so the
 * work stays small whatever the input.
 */
function expandCronField(field: string, { min, max }: CronField) {
  const parts = field.split(",", max - min + 2);
  if (parts.length > max - min + 1) return null;
  const values = new Set<number>();
  for (const part of parts) {
    const [range, stepText, ...extraSteps] = part.split("/");
    if (extraSteps.length > 0) return null;
    const step =
      stepText === undefined ? 1 : parseCronNumber(stepText, 1, max - min);
    if (step === null) return null;

    let start: number | null = min;
    let end: number | null = max;
    if (range !== "*") {
      const [startText, endText, ...extraEnds] = range.split("-");
      if (extraEnds.length > 0) return null;
      start = parseCronNumber(startText, min, max);
      if (endText !== undefined) end = parseCronNumber(endText, min, max);
      else if (stepText === undefined) end = start;
    }
    if (start === null || end === null || start > end) return null;

    for (let value = start; value <= end; value += step) values.add(value);
  }
  return [...values].sort((a, b) => a - b);
}

function getDayNames(dayOfWeek: string): string | null {
  const names = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
  ];
  function weekdayNumber(value: string): number {
    const numeric = parseCronNumber(value, 0, 7);
    if (numeric !== null) return numeric;
    return names.findIndex(
      (name) => name.slice(0, 3).toLowerCase() === value.toLowerCase(),
    );
  }

  const days = new Set<string>();
  const tokens = dayOfWeek.split(",", names.length + 2);
  if (tokens.length > names.length + 1) return null;
  for (const token of tokens) {
    const [range, stepText, extraStep] = token.split("/", 3);
    if (extraStep !== undefined) return null;
    const step = stepText === undefined ? 1 : parseCronNumber(stepText, 1, 7);
    if (step === null) return null;
    if (stepText !== undefined && /[a-z]/i.test(range)) return null;

    const [start, end, extraEnd] = range.split("-", 3);
    if (extraEnd !== undefined || (start === "*" && end !== undefined)) {
      return null;
    }
    const first = start === "*" ? 0 : weekdayNumber(start);
    let last = first;
    if (end !== undefined) last = weekdayNumber(end);
    else if (start === "*" || stepText !== undefined) last = Math.max(first, 6);
    if (first < 0 || last < 0) return null;
    const stop = last < first ? last + 7 : last;
    for (let day = first; day <= stop; day += step) days.add(names[day % 7]);
  }
  return [...days].join(", ");
}

function getMonthNames(months: number[]): string {
  const monthNames = months
    .map((m) => {
      const names = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
      ];
      return names[m - 1];
    })
    .join(", ");
  return monthNames;
}

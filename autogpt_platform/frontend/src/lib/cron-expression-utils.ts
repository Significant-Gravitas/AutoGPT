export type CronFrequency =
  | "every minute"
  | "hourly"
  | "daily"
  | "weekly"
  | "monthly"
  | "yearly"
  | "custom";

const CRON_FREQUENCIES: readonly string[] = [
  "every minute",
  "hourly",
  "daily",
  "weekly",
  "monthly",
  "yearly",
  "custom",
] satisfies CronFrequency[];

export function isCronFrequency(value: string): value is CronFrequency {
  return CRON_FREQUENCIES.includes(value);
}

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
  return describeCron(parts) ?? `Cron Expression: ${cronExpression}`;
}

/**
 * A plain-language description that says exactly when the expression runs,
 * or undefined when it can only be shown as written (or isn't a cron).
 */
export function describeCronExactly(
  cronExpression: string,
): string | undefined {
  const parts = cronExpression.trim().split(/\s+/);
  if (parts.length !== 5) return undefined;
  return describeCron(parts) ?? undefined;
}

function describeCron(parts: string[]): string | null {
  const [minute, hour, dayOfMonth, month, dayOfWeek] = parts;

  // A schedule can come from a workflow someone else published, so every
  // field is checked against its own range before anything is expanded.
  const expanded = parts
    .slice(0, FIELDS.length)
    .map((part, i) => expandCronField(part, FIELDS[i]));
  if (expanded.some((values) => values === null)) return null;
  const [minutes, hours, monthDays, months] = expanded as number[][];
  // Labels are built from the minutes and hours the fields select, never
  // from their text, so `0-59` or `12,*` read as what they run.
  const everyMinuteOfHour = minutes.length === 60;
  const everyHour = hours.length === 24;
  // "At 09:00, 17:00" can be said of a few times a day.
  const hasFewTimes = hours.length * minutes.length <= MOST_TIMES_NAMED;
  // `0-6`, `1-7` or `SUN-SAT` run on every day just as `*` does. With the day
  // of month restricted the two fields combine, so only `*` counts there.
  const everyWeekDay = isEveryWeekDay(dayOfWeek);
  const everyDay = dayOfMonth === "*" && month === "*" && everyWeekDay;

  if (everyDay && everyHour) {
    if (everyMinuteOfHour) return "Every minute";
    const step = getEvenStep(minutes, 60);
    if (step !== null) return `Every ${step} minutes`;
    if (minutes.length === 1 && !minute.includes("/")) {
      return `Every hour at minute ${minutes[0]}`;
    }
    // Existing schedules can have uneven gaps across an hour boundary.
    if (minutes.length <= MOST_MINUTES_NAMED) {
      const positions = minutes.map((value) => padZero(String(value)));
      const label = new Intl.ListFormat("en-US").format(positions);
      return `At ${minutes.length === 1 ? "minute" : "minutes"} ${label} of every hour`;
    }
    return null;
  }

  // Every N hours (e.g. 0 */2 * * *). Cron starts counting at hour zero
  // again each day, so a step that doesn't divide 24 leaves a shorter gap
  // before midnight, and the label says so.
  const hourStep = hour.includes("/") ? getStepFromZero(hours, 24) : null;
  if (
    everyDay &&
    hourStep !== null &&
    minutes.length === 1 &&
    minutes[0] === 0
  ) {
    return 24 % hourStep === 0
      ? `Every ${hourStep} hours`
      : `Every ${hourStep} hours, restarting at 00:00 each day`;
  }

  if (!hasFewTimes) return null;
  const times = formatTimes(hours, minutes);

  // Handle daily (e.g., 30 14 * * *)
  if (everyDay) return `Every day at ${times}`;

  // Handle weekly (e.g., 30 14 * * 1,3,5)
  if (!everyWeekDay && dayOfMonth === "*" && month === "*") {
    const days = getDayNames(dayOfWeek);
    return days ? `Every ${days} at ${times}` : null;
  }

  // Handle specific days with custom intervals (e.g., every N days)
  // This must come BEFORE the monthly check to avoid misinterpreting */N as monthly days.
  // Only a bare `*/N` is a day step: a list such as `*/30,*/1` runs on other
  // days too, so it is read below as the days it selects.
  if (isDayStep(dayOfMonth) && month === "*" && dayOfWeek === "*") {
    const interval = Number(dayOfMonth.slice(2));
    // Day steps start again on the 1st of each month, so a gap of more than
    // one day is uneven across month ends, and the label says so.
    return interval === 1
      ? `Every day at ${times}`
      : `Every ${interval} days at ${times}, restarting on the 1st of each month`;
  }

  // Handle monthly (e.g., 30 14 1,15 * *)
  if (dayOfMonth !== "*" && month === "*" && dayOfWeek === "*") {
    return `On day ${monthDays.join(", ")} of every month at ${times}`;
  }

  // Handle yearly schedules on the first day (e.g., 30 14 1 1,6,12 *)
  if (/^0*1$/.test(dayOfMonth) && month !== "*" && dayOfWeek === "*") {
    return `Every year on the 1st day of ${getMonthNames(months)} at ${times}`;
  }

  return null;
}

/**
 * The gap between values that start at zero and repeat evenly through the
 * field (0, 15, 30, 45 of 60), or null when the gaps differ or reset early.
 */
function getEvenStep(values: number[], size: number): number | null {
  const step = getStepFromZero(values, size);
  return step !== null && size % step === 0 ? step : null;
}

/**
 * The gap between values that start at zero and keep that gap up to the end
 * of the field (0, 5, 10, 15, 20 of 24), even when the last gap, back round to
 * zero, is shorter. Null when the values don't follow one step.
 */
function getStepFromZero(values: number[], size: number): number | null {
  if (values.length < 2 || values[0] !== 0) return null;
  const step = values[1];
  if (values.length !== Math.ceil(size / step)) return null;
  return values.every((value, i) => value === i * step) ? step : null;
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
    // APScheduler refuses a step larger than the span it steps through
    // (`30/45`, `1-1/1`, `5-10/6`), so such a field isn't supported here
    // either rather than being kept and then refused on save.
    if (range !== "*" && stepText !== undefined && step > end - start) {
      return null;
    }

    for (let value = start; value <= end; value += step) values.add(value);
  }
  return [...values].sort((a, b) => a - b);
}

/**
 * The days of the month a day-of-month field selects, in order, or null when
 * the field isn't supported (see expandCronField).
 */
export function expandMonthDays(dayOfMonth: string): number[] | null {
  if (dayOfMonth.length > MAX_CRON_LENGTH) return null;
  return expandCronField(dayOfMonth, FIELDS[2]);
}

/** Whether a day-of-month field is a bare step of days (`*\/N`). */
export function isDayStep(dayOfMonth: string): boolean {
  return /^\*\/\d+$/.test(dayOfMonth);
}

const WEEKDAY_NAMES = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
];

function getDayNames(dayOfWeek: string): string | null {
  const days = expandWeekDays(dayOfWeek);
  return days ? days.map((day) => WEEKDAY_NAMES[day]).join(", ") : null;
}

// Same input bound as backend/util/cron.py. Repeated weekdays are valid.
const MAX_CRON_LENGTH = 200;

export function expandWeekDays(dayOfWeek: string): number[] | null {
  if (dayOfWeek.length > MAX_CRON_LENGTH) return null;
  // backend/util/cron.py hands a lone `?` to APScheduler unchanged, which
  // refuses it; only `?` inside a list or with a step is expanded to days.
  if (dayOfWeek === "?") return null;
  function weekdayNumber(value: string): number {
    const numeric = parseCronNumber(value, 0, 7);
    if (numeric !== null) return numeric;
    return WEEKDAY_NAMES.findIndex(
      (name) => name.slice(0, 3).toLowerCase() === value.toLowerCase(),
    );
  }

  const days = new Set<number>();
  for (const token of dayOfWeek.split(",")) {
    const [range, stepText, extraStep] = token.split("/", 3);
    if (extraStep !== undefined) return null;
    // A weekday range spans at most eight entries (Sunday is also 7).
    // Every larger positive step selects only the first day, even if the
    // original decimal is too large to represent exactly in JavaScript.
    if (stepText !== undefined && !/^\d+$/.test(stepText)) return null;
    const step = stepText === undefined ? 1 : Math.min(8, Number(stepText));
    if (step === 0) return null;

    const [rawStart, end, extraEnd] = range.split("-", 3);
    // Within a list or with a step, the Scheduler reads `?` as `*`
    // (backend/util/cron.py).
    const start = rawStart === "?" ? "*" : rawStart;
    if (extraEnd !== undefined || (start === "*" && end !== undefined)) {
      return null;
    }
    const first = start === "*" ? 0 : weekdayNumber(start);
    let last = first;
    if (end !== undefined) last = weekdayNumber(end);
    else if (start === "*" || stepText !== undefined) last = Math.max(first, 6);
    if (first < 0 || last < 0) return null;
    const stop = last < first ? last + 7 : last;
    for (let day = first; day <= stop; day += step) days.add(day % 7);
  }
  // Week order, not listed order, so `5,1` and `1,5` read the same.
  return [...days].sort((a, b) => a - b);
}

/** Whether a day-of-week field runs on all seven days (`*`, `0-6`, `1-7`...). */
export function isEveryWeekDay(dayOfWeek: string): boolean {
  return expandWeekDays(dayOfWeek)?.length === 7;
}

export function isSupportedCronExpression(expression: string): boolean {
  if (expression.length > MAX_CRON_LENGTH) return false;
  const fields = expression.trim().split(/\s+/);
  return (
    fields.length === 5 &&
    FIELDS.every((limits, i) => expandCronField(fields[i], limits) !== null) &&
    expandWeekDays(fields[4]) !== null
  );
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

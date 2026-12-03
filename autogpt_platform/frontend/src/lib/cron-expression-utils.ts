export type CronFrequency =
  | "every minute"
  | "hourly"
  | "saved"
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
          customInterval: {
            unit: CustomIntervalUnit;
            value: number;
            fixedMinutes?: boolean;
          };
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
  if (Number.isInteger(value) && value >= 1 && value <= max) return undefined;
  return `Enter 1 to ${max} ${unit}`;
}

export function parseMinuteInterval(expression: string): string | undefined {
  return /^@every ([1-9]|[1-5][0-9]|60)m$/.exec(expression.trim())?.[1];
}

export function isUnevenMinuteStep(step: number): boolean {
  return Number.isInteger(step) && step > 0 && step < 60 && 60 % step !== 0;
}

export function describeHourlyMinuteStep(step: number): string {
  const minutes = Array.from({ length: Math.ceil(60 / step) }, (_, i) =>
    String(i * step).padStart(2, "0"),
  );
  return `At minutes ${minutes.join(", ")} of every hour`;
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
      if (customInterval.fixedMinutes || isUnevenMinuteStep(value))
        return `@every ${value}m`;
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
  const minutes = parseMinuteInterval(cronExpression);
  if (minutes) return `Every ${minutes} minutes`;

  const parts = cronExpression.trim().split(/\s+/);
  if (parts.length !== 5) {
    throw new Error("Invalid cron expression format.");
  }

  const [minute, hour, dayOfMonth, month, dayOfWeek] = parts;

  // Handle every minute
  if (cronExpression === "* * * * *") {
    return "Every minute";
  }

  // Handle minute intervals (e.g., */5 * * * *)
  if (
    /^\*\/\d+$/.test(minute) &&
    hour === "*" &&
    dayOfMonth === "*" &&
    month === "*" &&
    dayOfWeek === "*"
  ) {
    const interval = minute.substring(2);
    if (isUnevenMinuteStep(Number(interval))) {
      return describeHourlyMinuteStep(Number(interval));
    }
    return `Every ${interval} minutes`;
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
  if (
    dayOfMonth === "*" &&
    month === "*" &&
    dayOfWeek === "*" &&
    !minute.includes("/") &&
    !hour.includes("/")
  ) {
    return `Every day at ${formatTime(hour, minute)}`;
  }

  // Handle weekly (e.g., 30 14 * * 1,3,5)
  if (
    dayOfWeek !== "*" &&
    dayOfMonth === "*" &&
    month === "*" &&
    !minute.includes("/") &&
    !hour.includes("/")
  ) {
    const days = getDayNames(dayOfWeek);
    if (days) return `Every ${days} at ${formatTime(hour, minute)}`;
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
    !minute.includes("/") &&
    !hour.includes("/")
  ) {
    const interval = dayOfMonth.substring(2);
    return `Every ${interval} days at ${formatTime(hour, minute)}`;
  }

  // Handle monthly (e.g., 30 14 1,15 * *)
  // Check that dayOfMonth doesn't start with */ to avoid matching day intervals
  if (
    dayOfMonth !== "*" &&
    !dayOfMonth.startsWith("*/") &&
    month === "*" &&
    dayOfWeek === "*" &&
    !minute.includes("/") &&
    !hour.includes("/")
  ) {
    const days = dayOfMonth.split(",").map(Number);
    const dayList = days.join(", ");
    return `On day ${dayList} of every month at ${formatTime(hour, minute)}`;
  }

  // Handle yearly schedules on the first day (e.g., 30 14 1 1,6,12 *)
  if (
    /^0*1$/.test(dayOfMonth) &&
    month !== "*" &&
    dayOfWeek === "*" &&
    !minute.includes("/") &&
    !hour.includes("/")
  ) {
    const months = getMonthNames(month);
    return `Every year on the 1st day of ${months} at ${formatTime(hour, minute)}`;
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

function formatTime(hour: string, minute: string): string {
  // Cron expressions are now stored in the schedule's timezone (not UTC)
  // So we just format the time as-is without conversion
  const formattedHour = padZero(hour);
  const formattedMinute = padZero(minute);
  return `${formattedHour}:${formattedMinute}`;
}

function padZero(value: string): string {
  return value.padStart(2, "0");
}

function expandCronFieldList(field: string): number[] {
  const values: number[] = [];
  for (const part of field.split(",")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const rangeMatch = trimmed.match(/^(\d+)-(\d+)$/);
    if (rangeMatch) {
      const start = Number(rangeMatch[1]);
      const end = Number(rangeMatch[2]);
      if (Number.isFinite(start) && Number.isFinite(end) && start <= end) {
        for (let v = start; v <= end; v++) values.push(v);
        continue;
      }
    }
    values.push(Number(trimmed));
  }
  return values;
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
    if (/^0?[0-7]$/.test(value)) return Number(value);
    return names.findIndex(
      (name) => name.slice(0, 3).toLowerCase() === value.toLowerCase(),
    );
  }

  const days = new Set<string>();
  for (const token of dayOfWeek.split(",")) {
    const [start, end = start, extra] = token.split("-");
    const first = weekdayNumber(start);
    const last = weekdayNumber(end);
    if (first < 0 || last < 0 || extra !== undefined) return null;
    const stop = last < first ? last + 7 : last;
    for (let day = first; day <= stop; day++) days.add(names[day % 7]);
  }
  return [...days].join(", ");
}

function getMonthNames(month: string): string {
  const months = expandCronFieldList(month);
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
      return names[m - 1] || `Unknown(${m})`;
    })
    .join(", ");
  return monthNames;
}

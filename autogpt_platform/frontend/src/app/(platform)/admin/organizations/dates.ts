const DAY_MS = 24 * 60 * 60 * 1000;

// A plan stops at 00:00 UTC the day after its last day, and that day is the
// same one for all staff, whatever their time zone.
const LAST_DAY_FORMAT = new Intl.DateTimeFormat("en-US", {
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: "UTC",
});

export function formatLastDay(endsAt: Date | string) {
  return LAST_DAY_FORMAT.format(getLastDay(endsAt));
}

export function getLastDay(endsAt: Date | string) {
  return new Date(new Date(endsAt).getTime() - 1);
}

// "Oct 30", and "Dec 24, 2025" in another year.
export function formatPastDay(value: Date | string, now = new Date()) {
  const date = new Date(value);
  return date.toLocaleDateString("en-US", {
    day: "numeric",
    month: "short",
    year: date.getFullYear() === now.getFullYear() ? undefined : "numeric",
  });
}

export function formatDay(value: Date | string) {
  return new Date(value).toLocaleDateString("en-US", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

/** Whole days since *value* on the viewer's calendar; 0 is today. */
export function countDaysSince(value: Date | string, now = new Date()) {
  const date = new Date(value);
  return Math.max(0, Math.round((startOfDay(now) - startOfDay(date)) / DAY_MS));
}

function startOfDay(date: Date) {
  return new Date(
    date.getFullYear(),
    date.getMonth(),
    date.getDate(),
  ).getTime();
}

/** The day typed in a date field, as when a plan with that last day stops. */
export function parseLastDay(value: string) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return null;
  const lastDay = new Date(`${value}T00:00:00Z`);
  if (Number.isNaN(lastDay.getTime())) return null;
  return new Date(lastDay.getTime() + DAY_MS);
}

/** *endsAt*'s last day as a date field holds it. */
export function toDateField(endsAt: Date | string) {
  return getLastDay(endsAt).toISOString().slice(0, 10);
}

/** When a plan stops whose last day is moved a year on. */
export function addYear(endsAt: Date | string) {
  const next = new Date(endsAt);
  next.setUTCFullYear(next.getUTCFullYear() + 1);
  return next;
}

/** Days from *endsAt*'s last day to today, both as UTC days. */
export function countDaysPast(endsAt: Date | string, now = new Date()) {
  const lastDay = toDateField(endsAt);
  const today = now.toISOString().slice(0, 10);
  return Math.round((Date.parse(today) - Date.parse(lastDay)) / DAY_MS);
}

/** "189 days from today", for a day that is still to come. */
export function describeDaysAhead(endsAt: Date | string, now = new Date()) {
  const days = -countDaysPast(endsAt, now);
  if (days === 0) return "Today";
  return `${days.toLocaleString("en-US")} ${days === 1 ? "day" : "days"} from today`;
}

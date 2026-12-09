import { differenceInCalendarDays, format, isSameDay } from "date-fns";

// Times are read against the moment the feed was read, never the clock, so a
// render is the same however often it runs. A no-break space keeps "9:00 AM"
// on one line.
const NBSP = " ";

export function toDate(value: Date | string | null | undefined) {
  if (!value) return null;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function timeText(date: Date) {
  return format(date, "h:mm a").replace(" ", NBSP);
}

/** "today", "yesterday", "Mon" within the week, else "Nov 28". */
export function dayText(date: Date, now: Date) {
  const days = differenceInCalendarDays(now, date);
  if (days === 0) return "today";
  if (days === 1) return "yesterday";
  return weekdayText(date, now);
}

/** "Mon" within the week, today and yesterday included, else "Nov 28": a
 *  ledger's day column. */
export function weekdayText(date: Date, now: Date) {
  const days = differenceInCalendarDays(now, date);
  return days >= 0 && days < 7 ? format(date, "EEE") : format(date, "MMM d");
}

/** "Waiting since yesterday": only for an ask older than today. */
export function waitingSince(value: Date | string, now: Date) {
  const since = toDate(value);
  if (!since || isSameDay(since, now) || since > now) return null;
  return `Waiting since ${dayText(since, now)}`;
}

const WEEK_MS = 7 * 24 * 3_600_000;

/** Whether a task finished in the seven days before *now*, as the server
 *  counts "finished this week". */
export function finishedThisWeek(
  finishedAt: Date | string | null | undefined,
  now: Date,
) {
  const at = toDate(finishedAt);
  return at !== null && now.getTime() - at.getTime() <= WEEK_MS;
}

/** A finished task's day in a list: "Today", "Yesterday", "Mon". */
export function finishedWhen(
  value: Date | string | null | undefined,
  now: Date,
) {
  const date = toDate(value);
  if (!date) return "";
  const text = dayText(date, now);
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** A next run: "today 3:00 PM", "tomorrow 9:00 AM", "Friday 10:00 AM",
 *  "Dec 12, 9:00 AM". */
export function nextRunText(
  value: Date | string | null | undefined,
  now: Date,
) {
  const date = toDate(value);
  if (!date) return undefined;
  const time = timeText(date);
  const days = differenceInCalendarDays(date, now);
  if (days === 0) return `today ${time}`;
  if (days === 1) return `tomorrow ${time}`;
  if (days > 1 && days < 7) return `${format(date, "EEEE")} ${time}`;
  return `${format(date, "MMM d")}, ${time}`;
}

/** A next run as a row ends with it: "Mon, 8:00 AM" within the week, else
 *  "Dec 14, 8:00 AM"; none when it is not known. */
export function weekdayTimeText(
  value: Date | string | null | undefined,
  now: Date,
) {
  const date = toDate(value);
  if (!date) return undefined;
  const days = differenceInCalendarDays(date, now);
  const day =
    days >= 0 && days < 7 ? format(date, "EEE") : format(date, "MMM d");
  return `${day}, ${timeText(date)}`;
}

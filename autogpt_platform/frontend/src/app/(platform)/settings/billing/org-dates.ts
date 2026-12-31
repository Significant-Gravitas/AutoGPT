import { differenceInCalendarDays } from "date-fns";

export function plural(count: number, noun: string) {
  return `${count} ${count === 1 ? noun : `${noun}s`}`;
}

// Days under two weeks, weeks under ten weeks, then months.
export function roughSpan(days: number) {
  if (days < 14) return plural(days, "day");
  if (days < 70) return plural(Math.round(days / 7), "week");
  return plural(Math.round(days / 30.4), "month");
}

// How many days off a plan's last day is on the viewer's calendar; negative
// once it has passed. The plan counts until `endsAt`, 00:00 UTC on the day
// after its last.
export function daysToLastDay(endsAt: Date | string, now: Date) {
  const last = new Date(new Date(endsAt).getTime() - 1);
  const lastDay = new Date(
    last.getUTCFullYear(),
    last.getUTCMonth(),
    last.getUTCDate(),
  );
  return differenceInCalendarDays(lastDay, now);
}

// Orval writes a Date into the address with String(), which the server can't
// read, so the ISO text goes in its place.
export function asQueryDate(date: Date | undefined) {
  return date?.toISOString() as unknown as Date | undefined;
}

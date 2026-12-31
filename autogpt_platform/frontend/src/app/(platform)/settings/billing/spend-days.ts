import {
  endOfDay,
  endOfMonth,
  getDaysInMonth,
  isSameDay,
  isSameMonth,
  isSameYear,
  setDate,
  startOfDay,
  startOfMonth,
  subDays,
  subMonths,
} from "date-fns";

export type DaysChoice =
  | "this-month"
  | "last-month"
  | "last-30-days"
  | "since-start"
  | "chosen";

export interface ChosenDays {
  from: Date;
  to: Date;
}

// Days in the viewer's own time zone. Without `to` they run up to now, and
// without `from` they begin with the organization.
export interface SpendDays {
  from?: Date;
  to?: Date;
  // "Dec 1 to 23"
  label: string;
  // After an amount: "this month", "in November"
  when: string;
}

interface Args {
  choice: DaysChoice;
  chosen: ChosenDays | null;
  now: Date;
  orgName: string;
  madeAt: Date | null;
}

export function describeDays(args: Args): SpendDays {
  const { choice, chosen, now, orgName, madeAt } = args;
  if (choice === "chosen" && chosen) {
    const label = spanLabel(chosen.from, chosen.to, now);
    return {
      from: startOfDay(chosen.from),
      to: endOfDay(chosen.to),
      label,
      when: `from ${label}`,
    };
  }
  if (choice === "last-month") {
    const from = startOfMonth(subMonths(now, 1));
    const to = endOfMonth(from);
    return {
      from,
      to,
      label: spanLabel(from, to, now),
      when: `in ${monthName(from, now)}`,
    };
  }
  if (choice === "last-30-days") {
    const from = startOfDay(subDays(now, 29));
    return {
      from,
      label: spanLabel(from, now, now),
      when: "in the last 30 days",
    };
  }
  if (choice === "since-start")
    return {
      label: madeAt ? spanLabel(madeAt, now, now) : `Since ${orgName} started`,
      when: madeAt
        ? `since ${dayName(madeAt, now)}`
        : `since ${orgName} started`,
    };
  const from = startOfMonth(now);
  return { from, label: spanLabel(from, now, now), when: "this month" };
}

// The same days a month ago, to hold this month against.
export function sameDaysLastMonth(now: Date) {
  const from = startOfMonth(subMonths(now, 1));
  const lastDay = Math.min(now.getDate(), getDaysInMonth(from));
  const to = endOfDay(setDate(from, lastDay));
  return { from, to, label: spanLabel(from, to, now) };
}

function spanLabel(from: Date, to: Date, now: Date) {
  if (isSameDay(from, to)) return dayName(from, now);
  if (isSameMonth(from, to)) {
    const year = isSameYear(from, now) ? "" : `, ${from.getFullYear()}`;
    return `${monthAndDay(from)} to ${to.getDate()}${year}`;
  }
  return `${dayName(from, now)} to ${dayName(to, now)}`;
}

function dayName(day: Date, now: Date) {
  return isSameYear(day, now)
    ? monthAndDay(day)
    : `${monthAndDay(day)}, ${day.getFullYear()}`;
}

function monthAndDay(day: Date) {
  return day.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

function monthName(day: Date, now: Date) {
  return day.toLocaleDateString("en-US", {
    month: "long",
    ...(isSameYear(day, now) ? {} : { year: "numeric" }),
  });
}

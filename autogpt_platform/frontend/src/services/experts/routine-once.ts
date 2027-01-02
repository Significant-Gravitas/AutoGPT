interface OnceOptions {
  now?: Date;
  hasRun?: boolean;
  /** The browser's own without one. */
  timeZone?: string;
}

/** When a routine runs that runs once: "Once, on Dec 31 at 6:00 AM", "Ran once,
 *  …" once it has, and "Was due once, …" for one that missed it. With the year
 *  when it is another one. */
export function describeOnce(
  runAt: Date,
  { now = new Date(), hasRun = false, timeZone }: OnceOptions = {},
) {
  const yearOf = (date: Date) =>
    date.toLocaleDateString("en-US", { timeZone, year: "numeric" });
  const day = runAt.toLocaleDateString("en-US", {
    timeZone,
    month: "short",
    day: "numeric",
    ...(yearOf(runAt) !== yearOf(now) && { year: "numeric" }),
  });
  const hour = runAt.toLocaleTimeString("en-US", {
    timeZone,
    hour: "numeric",
    minute: "2-digit",
  });
  const what = hasRun
    ? "Ran once"
    : hasPassed(runAt, now)
      ? "Was due once"
      : "Once";
  return `${what}, on ${day} at ${hour}`;
}

export function hasPassed(time: Date, now = new Date()) {
  return time.getTime() <= now.getTime();
}

/** Tomorrow at the hour it had, as a date field takes it: "2027-01-01T06:00". In
 *  the browser's time zone without one. */
export function proposeNewTime(
  runAt: Date,
  now = new Date(),
  timeZone?: string,
) {
  // "2026-12-31 06:00:00".
  const clock = (date: Date) => date.toLocaleString("sv-SE", { timeZone });
  const next = new Date(`${clock(now).slice(0, 10)}T00:00:00Z`);
  next.setUTCDate(next.getUTCDate() + 1);
  return `${next.toISOString().slice(0, 10)}T${clock(runAt).slice(11, 16)}`;
}

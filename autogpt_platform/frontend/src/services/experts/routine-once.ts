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

/** Tomorrow at the hour it had, as a date field takes it: "2027-01-01T06:00". */
export function proposeNewTime(runAt: Date, now = new Date()) {
  const next = new Date(
    now.getFullYear(),
    now.getMonth(),
    now.getDate() + 1,
    runAt.getHours(),
    runAt.getMinutes(),
  );
  const two = (part: number) => String(part).padStart(2, "0");
  const day = `${next.getFullYear()}-${two(next.getMonth() + 1)}-${two(next.getDate())}`;
  return `${day}T${two(next.getHours())}:${two(next.getMinutes())}`;
}

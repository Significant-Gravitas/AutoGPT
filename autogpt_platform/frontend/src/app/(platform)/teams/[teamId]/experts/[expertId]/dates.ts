// Every day and hour on this page, in the reader's time zone.

const DAY_MS = 24 * 60 * 60 * 1000;

export interface ReaderClock {
  timeZone?: string;
  now?: Date;
}

/** "Thu, Dec 31" within two weeks of today, where the year can't be in doubt,
 *  "Nov 12" past that, and "Nov 12, 2026" when it is of another year. */
export function formatDay(date: Date, { timeZone, now }: ReaderClock = {}) {
  const today = now ?? new Date();
  const isNear = Math.abs(date.getTime() - today.getTime()) < 14 * DAY_MS;
  const yearOf = (at: Date) => dayKey(at, timeZone).slice(0, 4);
  const isOtherYear = yearOf(date) !== yearOf(today);
  return date.toLocaleDateString("en-US", {
    timeZone,
    month: "short",
    day: "numeric",
    ...(isNear ? { weekday: "short" } : isOtherYear && { year: "numeric" }),
  });
}

/** "9:00 AM". */
export function formatHour(date: Date, { timeZone }: ReaderClock = {}) {
  return date.toLocaleTimeString("en-US", {
    timeZone,
    hour: "numeric",
    minute: "2-digit",
  });
}

/** "Today, 9:00 AM", "Tue, 9:00 AM" in the last week, "Fri, Dec 18" before. */
export function formatWhen(date: Date, clock: ReaderClock = {}) {
  const day = nameNearDay(date, clock);
  return day ? `${day}, ${formatHour(date, clock)}` : formatDay(date, clock);
}

/** The same inside a sentence: "today at 9:00 AM", "on Fri, Dec 18". */
export function sayWhen(date: Date, clock: ReaderClock = {}) {
  const day = nameNearDay(date, clock);
  if (!day) return `on ${formatDay(date, clock)}`;
  const said = day === "Today" ? "today" : `on ${day}`;
  return `${said} at ${formatHour(date, clock)}`;
}

function nameNearDay(date: Date, { timeZone, now }: ReaderClock) {
  const today = now ?? new Date();
  if (dayKey(date, timeZone) === dayKey(today, timeZone)) return "Today";
  const age = today.getTime() - date.getTime();
  if (age < 0 || age >= 6 * DAY_MS) return null;
  return date.toLocaleDateString("en-US", { timeZone, weekday: "short" });
}

/** When Monday began, where the reader is. */
export function getWeekStart({ timeZone, now }: ReaderClock = {}) {
  const today = new Date(`${dayKey(now ?? new Date(), timeZone)}T00:00:00Z`);
  const monday = today.getTime() - ((today.getUTCDay() + 6) % 7) * DAY_MS;
  // Its midnight as if it were UTC, less how far the clock there is ahead. The
  // second time it is read off on the right side of a change to summer time.
  let start = monday;
  for (let i = 0; i < 2; i++) start = monday - getAhead(start, timeZone);
  return new Date(start);
}

function getAhead(at: number, timeZone?: string) {
  const clock = new Date(at).toLocaleString("sv-SE", { timeZone });
  return new Date(`${clock.replace(" ", "T")}Z`).getTime() - at;
}

// "2026-12-31".
function dayKey(date: Date, timeZone?: string) {
  return date.toLocaleDateString("en-CA", { timeZone });
}

/** The moment that "2026-12-31T09:00" is in a time zone, which need not be the
 *  browser's. Null for what isn't a time. */
export function readZoned(local: string, timeZone: string) {
  const asUTC = Date.parse(`${local}Z`);
  if (Number.isNaN(asUTC)) return null;
  // Twice, since the zone's distance can change between the two moments.
  const first = asUTC - distanceOf(new Date(asUTC), timeZone);
  return new Date(asUTC - distanceOf(new Date(first), timeZone));
}

// How far the zone's clock is ahead of UTC at a moment.
function distanceOf(at: Date, timeZone: string) {
  const clock = at.toLocaleString("sv-SE", { timeZone }).replace(" ", "T");
  return Date.parse(`${clock}Z`) - Math.floor(at.getTime() / 1000) * 1000;
}

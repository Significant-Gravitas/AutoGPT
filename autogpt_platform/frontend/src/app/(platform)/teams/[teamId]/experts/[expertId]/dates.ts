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
  return readClock(monday, timeZone);
}

// The moment a clock there shows what `asUTC` shows in UTC: less how far it is
// ahead. The second time that is read off on the right side of a change to summer
// time.
function readClock(asUTC: number, timeZone?: string) {
  let at = asUTC;
  for (let i = 0; i < 2; i++) at = asUTC - getAhead(at, timeZone);
  return new Date(at);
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
  return Number.isNaN(asUTC) ? null : readClock(asUTC, timeZone);
}

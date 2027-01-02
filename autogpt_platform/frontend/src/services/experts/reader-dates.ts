// Days and hours in the reader's time zone, as a team expert's page writes them.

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
  return readClock(monday, timeZone).at;
}

// The moment a clock there shows what `asUTC` shows in UTC. In the night it goes
// back an hour comes twice, and the first one counts. In the night it goes forward
// one is left out: `exists` is false then, and the moment is an hour later.
function readClock(asUTC: number, timeZone?: string) {
  // How far it is ahead a day before and a day after, so on either side of a
  // change.
  const moments = [-DAY_MS, DAY_MS].map(
    (away) => asUTC - getAhead(asUTC + away, timeZone),
  );
  const real = moments.filter((at) => at + getAhead(at, timeZone) === asUTC);
  return {
    at: new Date(real.length > 0 ? Math.min(...real) : moments[0]),
    exists: real.length > 0,
  };
}

function getAhead(at: number, timeZone?: string) {
  const clock = new Date(at).toLocaleString("sv-SE", { timeZone });
  return new Date(`${clock.replace(" ", "T")}Z`).getTime() - at;
}

// "2026-12-31".
function dayKey(date: Date, timeZone?: string) {
  return date.toLocaleDateString("en-CA", { timeZone });
}

/** "2026-12-31T09:00": what a clock there shows then, as a date field takes it. */
export function writeZoned(date: Date, timeZone?: string) {
  return date
    .toLocaleString("sv-SE", { timeZone })
    .slice(0, 16)
    .replace(" ", "T");
}

/** The moment that "2026-12-31T09:00" is in a time zone, which need not be the
 *  browser's. Null for what isn't a time, and for one that is left out there
 *  (`sayLeftOut`). */
export function readZoned(local: string, timeZone: string) {
  const asUTC = Date.parse(`${local}Z`);
  if (Number.isNaN(asUTC)) return null;
  const { at, exists } = readClock(asUTC, timeZone);
  return exists ? at : null;
}

/** Why a picked time can't be taken: the clocks go forward over it. Null for any
 *  other, and while none is picked. */
export function sayLeftOut(local: string, timeZone: string) {
  const asUTC = Date.parse(`${local}Z`);
  if (Number.isNaN(asUTC) || readClock(asUTC, timeZone).exists) return null;
  const shown = new Date(asUTC);
  const clock = { timeZone: "UTC" };
  return `There is no ${formatHour(shown, clock)} on ${formatDay(shown, clock)}: the clocks go forward then. Pick another time.`;
}

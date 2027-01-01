const MILLISECONDS_PER_SECOND = 1000;
const SECONDS_PER_MINUTE = 60;
const MINUTES_PER_HOUR = 60;
const HOURS_PER_DAY = 24;
const MILLISECONDS_PER_MINUTE = SECONDS_PER_MINUTE * MILLISECONDS_PER_SECOND;

// Reads the clock, so the server and the browser word it differently. Render
// <RelativeTime variant="short"> instead; ESLint allows this import only in
// the files on the relative-time allow-list in .eslintrc.json.
export function formatTimeAgo(input: Date | string | number): string {
  const date = new Date(input);
  const now = new Date();
  const diffMs = now.getTime() - date.getTime();
  const diffMins = Math.floor(diffMs / MILLISECONDS_PER_MINUTE);

  if (diffMins < 1) return "just now";
  if (diffMins < SECONDS_PER_MINUTE) return `${diffMins}m ago`;
  const diffHours = Math.floor(diffMins / MINUTES_PER_HOUR);
  if (diffHours < HOURS_PER_DAY) return `${diffHours}h ago`;
  const diffDays = Math.floor(diffHours / HOURS_PER_DAY);
  return `${diffDays}d ago`;
}

export function formatDate(date: Date) {
  return new Intl.DateTimeFormat("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(date));
}

const CALENDAR_DAY_MS =
  HOURS_PER_DAY * MINUTES_PER_HOUR * MILLISECONDS_PER_MINUTE;

/** A day inside a sentence: "today", "yesterday", "Dec 18", and with the year
 *  when it isn't this one. For what has happened: a day after today comes from
 *  a clock ahead of this one, and reads "today". */
export function formatDayInSentence(value: Date | string, now: Date) {
  const date = new Date(value);
  const midnight = (day: Date) =>
    Date.UTC(day.getFullYear(), day.getMonth(), day.getDate());
  const daysAgo = Math.round(
    (midnight(now) - midnight(date)) / CALENDAR_DAY_MS,
  );
  if (daysAgo <= 0) return "today";
  if (daysAgo === 1) return "yesterday";
  return date.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: date.getFullYear() === now.getFullYear() ? undefined : "numeric",
  });
}

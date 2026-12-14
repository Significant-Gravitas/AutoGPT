// A time as the backend stores it; any other date value is a calendar date.
const STORED_TIME = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/;

export function isStoredTime(value: unknown): value is string {
  return typeof value === "string" && STORED_TIME.test(value);
}

/** "2026-11-17 21:00": a stored time where the owner is, naming the zone when it isn't the browser's. */
export function timeText(value: string, zone: string) {
  const wall = wallTime(value, zone).replace("T", " ");
  return zone === browserZone() ? wall : `${wall} ${zoneLabel(value, zone)}`;
}

/** "2026-11-17T21:00": a stored time where the owner is, as a datetime-local box takes it. */
export function wallTime(value: string, zone: string) {
  const parts = partsOf(value, zone, {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hourCycle: "h23",
  });
  const seconds = parts.second === "00" ? "" : `:${parts.second}`;
  return `${parts.year}-${parts.month}-${parts.day}T${parts.hour}:${parts.minute}${seconds}`;
}

/** The zone the backend reads the owner's times in: their profile's, else UTC. */
export function ownerZone(timezone: string | undefined) {
  if (!timezone || timezone === "not-set") return "UTC";
  try {
    new Intl.DateTimeFormat("en-US", { timeZone: timezone });
    return timezone;
  } catch {
    return "UTC";
  }
}

function zoneLabel(value: string, zone: string) {
  return partsOf(value, zone, { timeZoneName: "short" }).timeZoneName ?? zone;
}

function browserZone() {
  return Intl.DateTimeFormat().resolvedOptions().timeZone;
}

function partsOf(
  value: string,
  zone: string,
  options: Intl.DateTimeFormatOptions,
): Record<string, string> {
  const parts = new Intl.DateTimeFormat("en-US", {
    ...options,
    timeZone: zone,
  }).formatToParts(new Date(value));
  return Object.fromEntries(parts.map((part) => [part.type, part.value]));
}

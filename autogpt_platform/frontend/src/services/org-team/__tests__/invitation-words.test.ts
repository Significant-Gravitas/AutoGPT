import { afterEach, expect, it } from "vitest";

import { daysStillOpen, formatOpenUntil } from "../invitation-words";

// Its last full day is Dec 23, wherever it is read.
const EXPIRES_AT = "2026-12-24T16:00:00Z";
const LAST_DAY = "Wed, Dec 23";

// Deleting TZ leaves Node in the last zone set, so restore the zone by name.
const START_ZONE =
  process.env.TZ ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
afterEach(() => {
  process.env.TZ = START_ZONE;
});

it.each([
  ["UTC", "2026-12-20T09:00:00Z", 3, LAST_DAY],
  ["UTC", "2026-12-23T23:59:00Z", 0, LAST_DAY],
  ["UTC", "2026-12-24T10:00:00Z", 0, "Thu, Dec 24, 4:00 PM"],
  ["America/Los_Angeles", "2026-12-21T05:00:00Z", 3, LAST_DAY],
  ["America/Los_Angeles", "2026-12-24T07:59:00Z", 0, LAST_DAY],
  ["America/Los_Angeles", "2026-12-24T08:00:00Z", 0, "Thu, Dec 24, 8:00 AM"],
  ["Pacific/Kiritimati", "2026-12-20T12:00:00Z", 2, LAST_DAY],
  ["Pacific/Kiritimati", "2026-12-23T09:59:00Z", 0, LAST_DAY],
  ["Pacific/Kiritimati", "2026-12-23T10:00:00Z", 1, "Fri, Dec 25, 6:00 AM"],
])(
  "in %s at %s, counts %i days to the day it names, %s",
  (zone, at, daysLeft, day) => {
    process.env.TZ = zone;
    const now = new Date(at);
    expect(daysStillOpen(EXPIRES_AT, now)).toBe(daysLeft);
    expect(formatOpenUntil(EXPIRES_AT, now).replaceAll("\u00a0", " ")).toBe(
      day,
    );
  },
);

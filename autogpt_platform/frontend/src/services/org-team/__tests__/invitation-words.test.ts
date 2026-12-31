import { afterEach, expect, it } from "vitest";

import {
  formatOpenUntil,
  openDaysLeft,
  openTimeLeft,
} from "../invitation-words";

// Its last full day is Dec 23, wherever it is read.
const EXPIRES_AT = "2026-12-24T16:00:00Z";
const LAST_DAY = "Wed, Dec 23";

// Deleting TZ leaves Node in the last zone set, so restore the zone by name.
const START_ZONE =
  process.env.TZ ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
afterEach(() => {
  process.env.TZ = START_ZONE;
});

const plain = (text: string) => text.replaceAll("\u00a0", " ");

it.each([
  ["UTC", "2026-12-20T09:00:00Z", 4, "4 days left", LAST_DAY],
  ["UTC", "2026-12-21T23:59:00Z", 3, "3 days left", LAST_DAY],
  ["UTC", "2026-12-22T00:00:00Z", 2, "Ends tomorrow", LAST_DAY],
  ["UTC", "2026-12-22T23:59:00Z", 2, "Ends tomorrow", LAST_DAY],
  ["UTC", "2026-12-23T00:00:00Z", 1, "Ends today", LAST_DAY],
  ["UTC", "2026-12-23T23:59:00Z", 1, "Ends today", LAST_DAY],
  [
    "UTC",
    "2026-12-24T00:00:00Z",
    null,
    "Ends Thu, 4:00 PM",
    "Thu, Dec 24, 4:00 PM",
  ],
  ["America/Los_Angeles", "2026-12-21T05:00:00Z", 4, "4 days left", LAST_DAY],
  ["America/Los_Angeles", "2026-12-24T07:59:00Z", 1, "Ends today", LAST_DAY],
  [
    "America/Los_Angeles",
    "2026-12-24T08:00:00Z",
    null,
    "Ends Thu, 8:00 AM",
    "Thu, Dec 24, 8:00 AM",
  ],
  ["Pacific/Kiritimati", "2026-12-20T12:00:00Z", 3, "3 days left", LAST_DAY],
  ["Pacific/Kiritimati", "2026-12-23T09:59:00Z", 1, "Ends today", LAST_DAY],
  [
    "Pacific/Kiritimati",
    "2026-12-23T10:00:00Z",
    null,
    "Ends Fri, 6:00 AM",
    "Fri, Dec 25, 6:00 AM",
  ],
])(
  "in %s at %s, counts %s to the day it names",
  (zone, at, days, inList, day) => {
    process.env.TZ = zone;
    const now = new Date(at);
    expect(openDaysLeft(EXPIRES_AT, now)).toBe(days);
    expect(plain(openTimeLeft(EXPIRES_AT, now))).toBe(inList);
    expect(plain(formatOpenUntil(EXPIRES_AT, now))).toBe(day);
  },
);

// The day it names is safe in every zone, so a morning's is a day earlier.
it.each([
  ["UTC", "2026-12-31T11:59:00Z", 6, "Tue, Jan 5"],
  ["UTC", "2026-12-31T12:00:00Z", 7, "Wed, Jan 6"],
  ["America/New_York", "2026-12-31T15:00:00Z", 7, "Wed, Jan 6"],
  ["Asia/Tokyo", "2026-12-31T01:00:00Z", 6, "Tue, Jan 5"],
])("in %s, sent at %s, has %i days, until %s", (zone, at, days, day) => {
  process.env.TZ = zone;
  const now = new Date(at);
  const end = new Date(now.getTime() + 7 * 24 * 60 * 60 * 1000);
  expect(openDaysLeft(end, now)).toBe(days);
  expect(plain(formatOpenUntil(end, now))).toBe(day);
});

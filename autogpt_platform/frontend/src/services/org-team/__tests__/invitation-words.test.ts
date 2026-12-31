import { expect, it } from "vitest";

import { daysStillOpen, formatOpenUntil } from "../invitation-words";

it.each([
  ["days before", "2026-12-24T16:00:00Z", "2026-12-20T09:00:00Z", 3],
  ["on its last full day", "2026-12-24T16:00:00Z", "2026-12-23T23:59:00Z", 0],
  ["in its last hours", "2026-12-24T16:00:00Z", "2026-12-24T10:00:00Z", 0],
])("counts the days to the day it names: %s", (_, expiresAt, at, daysLeft) => {
  const now = new Date(at);
  expect(daysStillOpen(expiresAt, now)).toBe(daysLeft);
  expect(formatOpenUntil(expiresAt, now).replaceAll("\u00a0", " ")).toBe(
    now.getUTCDate() === 24 ? "Thu, Dec 24, 4:00 PM" : "Wed, Dec 23",
  );
});

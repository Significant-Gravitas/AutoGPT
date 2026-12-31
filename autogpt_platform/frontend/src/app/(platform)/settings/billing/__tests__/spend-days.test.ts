import { afterEach, expect, it, vi } from "vitest";

import { describeDays, sameDaysLastMonth } from "../spend-days";

afterEach(() => vi.unstubAllEnvs());

it("counts days as the reader's own clock does, not UTC's", () => {
  vi.stubEnv("TZ", "America/New_York");
  // Dec 1 in UTC, and still Nov 30 in New York.
  const now = new Date("2026-12-01T03:00:00Z");
  const args = { chosen: null, now, orgName: "Acme", madeAt: null };

  expect(describeDays({ ...args, choice: "this-month" })).toEqual({
    from: new Date("2026-11-01T04:00:00Z"),
    label: "Nov 1 to 30",
    when: "this month",
    within: "from Nov 1 to 30",
  });
  expect(
    describeDays({
      ...args,
      choice: "chosen",
      chosen: { from: new Date(2026, 10, 2), to: new Date(2026, 10, 3) },
    }),
  ).toMatchObject({
    from: new Date("2026-11-02T05:00:00Z"),
    to: new Date("2026-11-04T04:59:59.999Z"),
  });
});

it("holds the 31st against a shorter month's last day", () => {
  vi.stubEnv("TZ", "UTC");
  expect(sameDaysLastMonth(new Date("2027-03-31T12:00:00Z"))).toEqual({
    from: new Date("2027-02-01T00:00:00Z"),
    to: new Date("2027-02-28T23:59:59.999Z"),
    label: "Feb 1 to 28",
  });
});

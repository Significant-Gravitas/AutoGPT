import { describe, expect, it } from "vitest";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { formatComingPlanDay, msUntilPlanStatusChanges } from "../plan-status";

const NOW = Date.parse("2027-01-05T12:00:00Z");
const FIVE_MINUTES = 5 * 60_000;

function status(endsInMs: number | null, accessEndsInMs = endsInMs) {
  const at = (ms: number | null) => (ms === null ? null : new Date(NOW + ms));
  return {
    state: "ending",
    ends_at: at(endsInMs),
    full_access_until: at(accessEndsInMs),
    org_id: "org-acme",
    org_name: "Acme",
    owner_name: "Dana",
    can_renew: true,
  } as OrgPlanStatus;
}

describe("when the plan status is asked again", () => {
  it.each([
    ["just after the end date", status(30_000), 31_000],
    [
      "just after the grace days, once the end date has passed",
      status(-60_000, 90_000),
      91_000,
    ],
    [
      "at the poll, when the next boundary is further off",
      status(60 * 60_000),
      FIVE_MINUTES,
    ],
    ["within the second, when a boundary has just passed", status(-400), 600],
    ["at the poll, with no end date", status(null), FIVE_MINUTES],
    [
      "at the poll, once every boundary has passed",
      status(-60_000),
      FIVE_MINUTES,
    ],
    ["at the poll, before the status is known", null, FIVE_MINUTES],
  ])("%s", (_when, given, expected) => {
    expect(msUntilPlanStatusChanges(given, NOW)).toBe(expected);
  });
});

describe("a last day around the turn of the year", () => {
  const ends = "2027-01-08T00:00:00Z";

  it.each([
    [
      "with its weekday and no year when it is near",
      "2026-12-28",
      "Thu, Jan 7",
    ],
    ["with its year when it is further off", "2026-12-20", "Jan 7, 2027"],
    ["with no year in its own year", "2027-01-05", "Thu, Jan 7"],
  ])("is written %s", (_, today, day) => {
    expect(formatComingPlanDay(ends, new Date(`${today}T12:00:00Z`))).toBe(day);
  });
});

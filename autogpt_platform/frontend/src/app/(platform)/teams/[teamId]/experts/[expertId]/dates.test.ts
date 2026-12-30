import { describe, expect, it } from "vitest";

import { formatDay, formatWhen, isThisWeek, readZoned, sayWhen } from "./dates";

// A Wednesday.
const now = new Date("2026-12-30T15:00:00Z");
const LONDON = { timeZone: "Europe/London", now };

describe("days on the page", () => {
  it.each([
    ["2026-12-30T09:00:00Z", "Today, 9:00 AM", "today at 9:00 AM"],
    ["2026-12-29T09:00:00Z", "Tue, 9:00 AM", "on Tue at 9:00 AM"],
    ["2026-12-25T09:00:00Z", "Fri, 9:00 AM", "on Fri at 9:00 AM"],
    ["2026-12-18T09:00:00Z", "Fri, Dec 18", "on Fri, Dec 18"],
    ["2026-11-12T09:00:00Z", "Nov 12", "on Nov 12"],
    ["2025-11-12T09:00:00Z", "Nov 12, 2025", "on Nov 12, 2025"],
  ])("says %s as %s", (at, listed, said) => {
    expect(formatWhen(new Date(at), LONDON)).toBe(listed);
    expect(sayWhen(new Date(at), LONDON)).toBe(said);
  });

  it("names a day of another year with it", () => {
    expect(formatDay(new Date("2027-01-07T09:00:00Z"), LONDON)).toBe(
      "Thu, Jan 7, 2027",
    );
  });

  it("counts a week from Monday, where the reader is", () => {
    const at = (time: string) => new Date(time);
    expect(isThisWeek(at("2026-12-28T00:30:00Z"), LONDON)).toBe(true);
    expect(isThisWeek(at("2026-12-27T23:30:00Z"), LONDON)).toBe(false);
    // Still Sunday evening in Chicago.
    const chicago = { timeZone: "America/Chicago", now };
    expect(isThisWeek(at("2026-12-28T00:30:00Z"), chicago)).toBe(false);
  });

  it.each([
    ["2026-12-31T09:00", "Europe/London", "2026-12-31T09:00:00.000Z"],
    ["2026-07-01T09:00", "Europe/London", "2026-07-01T08:00:00.000Z"],
    ["2026-12-31T09:00", "America/Chicago", "2026-12-31T15:00:00.000Z"],
    // The clocks go forward that night.
    ["2026-03-29T09:00", "Europe/Berlin", "2026-03-29T07:00:00.000Z"],
  ])("reads %s in %s", (local, timeZone, at) => {
    expect(readZoned(local, timeZone)?.toISOString()).toBe(at);
  });
});

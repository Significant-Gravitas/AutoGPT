import { describe, expect, it, onTestFinished, vi } from "vitest";

import {
  formatDay,
  formatWhen,
  getWeekStart,
  readZoned,
  sayLeftOut,
  sayWhen,
} from "./reader-dates";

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

  it.each([
    ["near, so its weekday says enough", "2027-01-07T09:00Z", "Thu, Jan 7"],
    ["further away", "2027-01-20T09:00Z", "Jan 20, 2027"],
  ])("names a day of another year that is %s", (_, at, words) => {
    expect(formatDay(new Date(at), LONDON)).toBe(words);
  });

  it.each([
    ["in London", "Europe/London", "2026-12-30T15:00Z", "2026-12-28T00:00Z"],
    // Still Sunday evening there.
    ["in Chicago", "America/Chicago", "2026-12-28T00:30Z", "2026-12-21T06:00Z"],
    ["in India", "Asia/Kolkata", "2026-12-28T00:30Z", "2026-12-27T18:30Z"],
    [
      "over New Year",
      "Europe/London",
      "2027-01-02T12:00Z",
      "2026-12-28T00:00Z",
    ],
    // Summer time began that Sunday.
    [
      "after the change",
      "Europe/London",
      "2026-03-30T12:00Z",
      "2026-03-29T23:00Z",
    ],
    [
      "before the change",
      "Europe/London",
      "2026-03-29T12:00Z",
      "2026-03-23T00:00Z",
    ],
  ])("begins the week on Monday %s", (_, timeZone, at, start) => {
    expect(getWeekStart({ timeZone, now: new Date(at) })).toEqual(
      new Date(start),
    );
  });

  it.each([
    ["2026-12-31T09:00", "Europe/London", "2026-12-31T09:00:00.000Z"],
    ["2026-07-01T09:00", "Europe/London", "2026-07-01T08:00:00.000Z"],
    ["2026-12-31T09:00", "America/Chicago", "2026-12-31T15:00:00.000Z"],
    // The clocks go forward that night.
    ["2026-03-29T09:00", "Europe/Berlin", "2026-03-29T07:00:00.000Z"],
    // The hour comes twice: the first one.
    ["2027-10-31T01:30", "Europe/London", "2027-10-31T00:30:00.000Z"],
    ["2027-11-07T01:30", "America/New_York", "2027-11-07T05:30:00.000Z"],
  ])("reads %s in %s", (local, timeZone, at) => {
    expect(readZoned(local, timeZone)?.toISOString()).toBe(at);
    expect(sayLeftOut(local, timeZone)).toBeNull();
  });

  it.each([
    ["2027-03-28T01:30", "Europe/London", "1:30 AM on Mar 28"],
    ["2027-03-14T02:30", "America/New_York", "2:30 AM on Mar 14"],
  ])("knows that %s is left out in %s", (local, timeZone, time) => {
    vi.useFakeTimers({ toFake: ["Date"], now: new Date("2027-01-05T12:00Z") });
    onTestFinished(() => void vi.useRealTimers());
    expect(readZoned(local, timeZone)).toBeNull();
    expect(sayLeftOut(local, timeZone)).toBe(
      `There is no ${time}: the clocks go forward then. Pick another time.`,
    );
  });
});

import { describe, expect, it } from "vitest";
import { describeOnce, proposeNewTime } from "./routine-once";

// Local times, as the page shows them.
const NEW_YEARS_EVE = new Date(2026, 11, 31, 12, 0);
const NEW_YEARS_DAY = new Date(2027, 0, 1, 12, 0);

describe("describeOnce", () => {
  it.each([
    [
      new Date(2026, 11, 31, 6, 0),
      NEW_YEARS_EVE,
      "Was due once, on Dec 31 at 6:00 AM",
    ],
    [
      new Date(2026, 11, 31, 6, 0),
      NEW_YEARS_DAY,
      "Was due once, on Dec 31, 2026 at 6:00 AM",
    ],
    [
      new Date(2027, 0, 1, 0, 5),
      NEW_YEARS_EVE,
      "Once, on Jan 1, 2027 at 12:05 AM",
    ],
    [new Date(2027, 0, 1, 18, 30), NEW_YEARS_DAY, "Once, on Jan 1 at 6:30 PM"],
  ])("%s, read %s", (runAt, now, words) => {
    // Some systems put a narrow space before AM and PM.
    expect(describeOnce(runAt, { now }).replace(/\s/g, " ")).toBe(words);
  });
});

it("says that it ran, whatever the time is now", () => {
  const say = (now: Date) =>
    describeOnce(new Date(2026, 11, 31, 6, 0), { now, hasRun: true }).replace(
      /\s/g,
      " ",
    );
  expect(say(NEW_YEARS_EVE)).toBe("Ran once, on Dec 31 at 6:00 AM");
  expect(say(NEW_YEARS_DAY)).toBe("Ran once, on Dec 31, 2026 at 6:00 AM");
});

it("says the day, the hour and the year of the zone it is given", () => {
  const runAt = new Date("2027-01-01T03:00:00Z");
  const now = new Date("2026-12-31T12:00:00Z");
  const say = (timeZone: string) =>
    describeOnce(runAt, { now, timeZone }).replace(/\s/g, " ");
  expect(say("Europe/London")).toBe("Once, on Jan 1, 2027 at 3:00 AM");
  expect(say("America/Chicago")).toBe("Once, on Dec 31 at 9:00 PM");
});

describe("proposeNewTime", () => {
  it.each([
    [NEW_YEARS_EVE, "2027-01-01T06:05"],
    [NEW_YEARS_DAY, "2027-01-02T06:05"],
    [new Date(2028, 1, 28, 23, 59), "2028-02-29T06:05"],
  ])("is tomorrow at the old hour, on %s", (now, proposed) => {
    expect(proposeNewTime(new Date(2026, 11, 31, 6, 5), now)).toBe(proposed);
  });

  it("is so by the clock of another time zone", () => {
    const runAt = new Date("2027-06-30T05:00:00Z");
    const now = new Date("2027-07-01T23:30:00Z");
    expect(proposeNewTime(runAt, now, "Europe/London")).toBe(
      "2027-07-03T06:00",
    );
    expect(proposeNewTime(runAt, now, "America/Chicago")).toBe(
      "2027-07-02T00:00",
    );
  });
});

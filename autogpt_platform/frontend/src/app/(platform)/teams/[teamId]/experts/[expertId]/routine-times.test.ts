import { describe, expect, it } from "vitest";

import { describeTimes } from "./routine-times";

const LONDON = "Europe/London";

function say(...crons: string[]) {
  return describeTimes({ crons, timezone: LONDON, run_at: null }, LONDON);
}

describe("describeTimes", () => {
  it.each([
    ["0 9 * * 1-5", "Weekdays at 9:00 AM"],
    ["0 9 * * 1,2,3,4,5", "Weekdays at 9:00 AM"],
    ["0 8 * * 1", "Mondays at 8:00 AM"],
    ["30 16 * * 5", "Fridays at 4:30 PM"],
    ["5 0 * * *", "Every day at 12:05 AM"],
    ["0 12 * * 0,6", "Weekends at 12:00 PM"],
    ["0 12 * * 6,7", "Weekends at 12:00 PM"],
    ["0 9 * * 1,3,5", "Mondays, Wednesdays and Fridays at 9:00 AM"],
    // One from the roster, whose minute isn't picked yet.
    ["H 9 * * 1-5", "Weekdays, between 9:00 and 10:00 AM"],
    ["H 11 * * 1", "Mondays, between 11:00 AM and 12:00 PM"],
    ["H 12 * * 1", "Mondays, between 12:00 and 1:00 PM"],
    ["H 23 * * *", "Every day, between 11:00 PM and 12:00 AM"],
    ["H 9 1 * *", "On day 1 of every month, between 9:00 and 10:00 AM"],
    [
      "H 9,15 * * *",
      "Every day, between 9:00 and 10:00 AM and between 3:00 and 4:00 PM",
    ],
    ["H */2 * * *", "Every 2 hours"],
    ["H * * * *", "Every hour"],
    ["H * * * 1-5", "Weekdays, every hour"],
    ["H 9-17 * * *", "Every hour between 9:00 AM and 6:00 PM"],
    ["H 9-17/2 * * 1", "Mondays, every 2 hours between 9:00 AM and 6:00 PM"],
    ["0 9-17/2 * * *", "Every 2 hours from 9:00 AM to 5:00 PM"],
    ["30 9-17 * * 1-5", "Weekdays, every hour from 9:30 AM to 5:30 PM"],
    ["15 * * * *", "Every hour at minute 15"],
    // "To" is the last run, not the end of the range.
    ["0 9-16/2 * * *", "Every 2 hours from 9:00 AM to 3:00 PM"],
    ["0 9-11 * * *", "Every hour from 9:00 to 11:00 AM"],
    ["H 13-16 * * *", "Every hour between 1:00 and 5:00 PM"],
    ["H 20-23 * * *", "Every hour between 8:00 PM and 12:00 AM"],
    // What the words can't say, and never with a minute nobody chose.
    ["H 9-17 1 * *", "On its own schedule (H 9-17 1 * *)"],
    ["0 1,2,5,9,11 * * *", "On its own schedule (0 1,2,5,9,11 * * *)"],
    ["never", "On its own schedule (never)"],
    // Not the same distance all day long.
    ["0 */13 * * *", "On its own schedule (0 */13 * * *)"],
    ["H */5 1 * *", "On its own schedule (H */5 1 * *)"],
    ["0 */5 * * *", "Every 5 hours from 12:00 AM to 8:00 PM"],
    ["0 */3,13 * * *", "On its own schedule (0 */3,13 * * *)"],
    ["0 9-17/2,20 * * *", "On its own schedule (0 9-17/2,20 * * *)"],
    // Over the end of the week.
    ["0 9 * * 1,6-1", "Mondays, Saturdays and Sundays at 9:00 AM"],
    ["0 9 * * 5-7", "Fridays, Saturdays and Sundays at 9:00 AM"],
    // The rest as the app says a schedule.
    ["0 */2 * * *", "Every 2 hours"],
    ["0 */12 * * *", "Every 12 hours"],
    ["0 9 1 * *", "On day 1 of every month at 09:00"],
  ])("says %s as %s", (cron, words) => {
    expect(say(cron)).toBe(words);
  });

  it("joins several times", () => {
    expect(say("0 9 * * 1", "0 14 * * 4")).toBe(
      "Mondays at 9:00 AM and Thursdays at 2:00 PM",
    );
  });

  it("names a time zone that isn't the reader's", () => {
    const routine = { crons: ["0 9 * * 1"], timezone: LONDON, run_at: null };
    expect(describeTimes(routine, "America/Chicago")).toBe(
      "Mondays at 9:00 AM (Europe/London)",
    );
    expect(describeTimes({ ...routine, timezone: null }, LONDON)).toBe(
      "Mondays at 9:00 AM",
    );
  });

  it("says when one that runs once does", () => {
    const now = new Date(2026, 11, 29, 12);
    const at = (run_at: Date, ran_at: Date | null = null) =>
      describeTimes({ crons: [], timezone: null, run_at, ran_at }, "UTC", now);
    expect(at(new Date(2026, 11, 31, 9))).toBe("Once, on Dec 31 at 9:00 AM");
    expect(at(new Date(2027, 1, 7, 15, 30))).toBe(
      "Once, on Feb 7, 2027 at 3:30 PM",
    );
    const over = new Date(2026, 11, 28, 9);
    expect(at(over)).toBe("Was due once, on Dec 28 at 9:00 AM");
    expect(at(over, new Date(2026, 11, 28, 9, 2))).toBe(
      "Ran once, on Dec 28 at 9:00 AM",
    );
  });
});

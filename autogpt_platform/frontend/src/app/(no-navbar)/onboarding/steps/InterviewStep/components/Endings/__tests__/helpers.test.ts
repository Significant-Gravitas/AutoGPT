import { describe, expect, it } from "vitest";
import {
  coveredCount,
  meterCopy,
  screenEndingOf,
  typedEndingOf,
  typedStartBody,
} from "../helpers";

describe("the coverage meter's line", () => {
  it("says all five are covered once nothing is left", () => {
    const all = ["work", "team", "week", "first_task", "tools"];
    expect(meterCopy(all, false)).toBe("All five covered");
    expect(meterCopy(all, true)).toBe("All five covered");
  });

  it("names both topics left when two are", () => {
    expect(meterCopy(["work", "team", "week"], false)).toBe(
      "2 to go: a first task, your tools",
    );
  });

  it("names the one topic left", () => {
    expect(meterCopy(["work", "team", "week", "tools"], false)).toBe(
      "1 to go: a first task",
    );
  });

  it("names only the next topic when three or more are left", () => {
    expect(meterCopy(["work"], false)).toBe("4 to go, next: who you work with");
    expect(meterCopy([], false)).toBe("5 to go, next: your work");
  });

  it("says how many were covered when the interview ended early", () => {
    expect(meterCopy(["work", "team"], true)).toBe("2 of 5 covered");
    expect(meterCopy([], true)).toBe("0 of 5 covered");
  });

  it("never counts a topic the meter does not know", () => {
    expect(coveredCount(["work", "pricing", "work"])).toBe(1);
    expect(meterCopy(["work", "pricing"], true)).toBe("1 of 5 covered");
  });
});

describe("the typed ending by screen size", () => {
  it("gives a phone the meter and a wide screen the card", () => {
    expect(screenEndingOf(true)).toBe("06-coverage-ring");
    expect(screenEndingOf(false)).toBe("02-profile-card");
  });

  it("lets a tester's pick win over the screen", () => {
    expect(typedEndingOf("02-profile-card", true)).toBe("02-profile-card");
    expect(typedEndingOf(null, true)).toBe("06-coverage-ring");
  });

  it("sends the screen's ending with every typed start", () => {
    expect(typedStartBody(null, "06-coverage-ring", null)).toEqual({
      screen_ending: "06-coverage-ring",
    });
    expect(
      typedStartBody("02-profile-card", "06-coverage-ring", "session-1"),
    ).toEqual({
      ending_pick: "02-profile-card",
      screen_ending: "06-coverage-ring",
      start_over: true,
      start_over_from: "session-1",
    });
  });
});

import { describe, expect, it } from "vitest";

import { whatRoutinesLost, whichRoutinesUseIt } from "./helpers";

describe("whichRoutinesUseIt", () => {
  it.each([
    [[], null],
    [["A"], "“A” uses it"],
    [["A", "B"], "“A” and “B” use it"],
    [["A", "B", "C"], "3 routines use it"],
  ])("for %j", (titles, line) => {
    expect(whichRoutinesUseIt(titles)).toBe(line);
  });
});

describe("whatRoutinesLost", () => {
  it.each([
    [["A"], false, "“A” can't use Google any more."],
    [["A", "B"], false, "“A” and “B” can't use Google any more."],
    [["A", "B", "C"], false, "3 routines can't use Google any more."],
    [["A"], true, "“A” doesn't have Google back."],
    [["A", "B"], true, "2 routines don't have Google back."],
    [
      null,
      false,
      "Any of Quinn's routines that used Google can't use it any more. We couldn't check which ones.",
    ],
  ])("for %j, back: %s", (titles, isBack, line) => {
    expect(
      whatRoutinesLost({
        expertName: "Quinn",
        titles,
        service: "Google",
        isBack,
      }),
    ).toBe(line);
  });
});

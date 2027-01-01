import { describe, expect, it } from "vitest";

import { formatDayInSentence } from "./time";

const NOW = new Date(2026, 11, 29, 12);

describe("formatDayInSentence", () => {
  it.each([
    ["this morning", new Date(2026, 11, 29, 0, 1), "today"],
    ["later today", new Date(2026, 11, 29, 23), "today"],
    ["tomorrow, by a clock ahead of this one", new Date(2026, 11, 30), "today"],
    ["late yesterday", new Date(2026, 11, 28, 23, 59), "yesterday"],
    ["two days ago", new Date(2026, 11, 27, 23, 59), "Dec 27"],
    ["the first of this year", new Date(2026, 0, 1), "Jan 1"],
    ["last year", new Date(2025, 11, 31), "Dec 31, 2025"],
  ])("says %s", (_when, date, words) => {
    expect(formatDayInSentence(date, NOW)).toBe(words);
    expect(formatDayInSentence(date.toISOString(), NOW)).toBe(words);
  });
});

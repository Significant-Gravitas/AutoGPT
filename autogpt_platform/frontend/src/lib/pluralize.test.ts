import { describe, expect, it } from "vitest";
import { formatCount, pluralize } from "./pluralize";

describe("pluralize", () => {
  it("uses singular only when count is 1", () => {
    expect(pluralize(0, "task")).toBe("tasks");
    expect(pluralize(1, "task")).toBe("task");
    expect(pluralize(2, "task")).toBe("tasks");
    expect(pluralize(1000, "run")).toBe("runs");
  });

  it("supports custom irregular plurals", () => {
    expect(pluralize(1, "entry", "entries")).toBe("entry");
    expect(pluralize(0, "entry", "entries")).toBe("entries");
    expect(pluralize(3, "entry", "entries")).toBe("entries");
  });
});

describe("formatCount", () => {
  it("formats localized counts paired with the inflected noun", () => {
    expect(formatCount(0, "run")).toBe("0 runs");
    expect(formatCount(1, "run")).toBe("1 run");
    expect(formatCount(2, "run")).toBe("2 runs");
    expect(formatCount(1200, "run")).toBe(`${(1200).toLocaleString()} runs`);
    expect(formatCount(1, "step")).toBe("1 step");
    expect(formatCount(3, "step")).toBe("3 steps");
  });
});

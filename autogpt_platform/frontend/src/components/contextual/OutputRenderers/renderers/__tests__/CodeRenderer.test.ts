import { describe, expect, test } from "vitest";
import { globalRegistry } from "../../index";

describe("which renderer a plain string output gets", () => {
  test.each([
    [
      "a bracket",
      "Dear board,\n\nThe 2025 report was not filed by the deadline (31 May 2026).\n\nRegards",
    ],
    [
      "a semicolon",
      "Dear board,\n\nThe report is late; please file it within ten working days.\n\nRegards",
    ],
    ["a square bracket", "See the attached summary [page 4] for the figures."],
  ])("prose with %s is shown as text", (_case, value) => {
    expect(globalRegistry.getRenderer(value)?.name).toBe("TextRenderer");
  });

  test.each([
    ["a declaration", "const total = items.length"],
    ["a statement ending in a semicolon", "total = compute(a, b);"],
    ["a block", "if (ready) {\n  start();\n}"],
    ["markup", "<div>Hello</div>"],
  ])("code with %s is still shown as code", (_case, value) => {
    expect(globalRegistry.getRenderer(value)?.name).toBe("CodeRenderer");
  });
});

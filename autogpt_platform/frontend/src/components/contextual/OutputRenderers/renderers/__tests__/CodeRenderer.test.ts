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
    ["an aside in brackets", "Please call me (or Sam) tomorrow."],
    ["a negative amount", "Net loss was $(1.2M) this year."],
  ])("prose with %s is shown as text", (_case, value) => {
    expect(globalRegistry.getRenderer(value)?.name).toBe("TextRenderer");
  });

  test.each([
    ["a declaration", "const total = items.length"],
    ["a statement ending in a semicolon", "total = compute(a, b);"],
    ["a block", "if (ready) {\n  start();\n}"],
    ["markup", "<div>Hello</div>"],
    ["a one-line call", 'print("hello world")'],
    ["an assignment", "squares = [x * x for x in range(10)]"],
    [
      "SQL without a semicolon",
      "SELECT country, COUNT(*) AS n\nFROM users\nGROUP BY country",
    ],
    ["a shell command substitution", "kill $(lsof -t -i:3000)"],
  ])("code with %s is still shown as code", (_case, value) => {
    expect(globalRegistry.getRenderer(value)?.name).toBe("CodeRenderer");
  });

  // A FROM searched for without a bound backtracks quadratically: seconds here.
  test("a long output of SELECT lines with no FROM is classified quickly", () => {
    const value = "SELECT a\n".repeat(50_000);
    const started = performance.now();
    globalRegistry.getRenderer(value);
    expect(performance.now() - started).toBeLessThan(1_000);
  });
});

import { describe, expect, it } from "vitest";
import { hidesTextWhenRendered, looksLikeMarkdown } from "./markdown-detection";

describe("hidesTextWhenRendered", () => {
  it.each([
    [
      "a link reference definition",
      "See [the docs][d].\n\n[d]: https://example.com/hidden",
    ],
    ["a footnote definition", "True.[^1]\n\n[^1]: Only partly."],
    ["a link's title", '[docs](https://example.com "said only on hover")'],
    [
      "an image's title",
      "![chart](https://example.com/c.png 'said only on hover')",
    ],
    [
      "a table row wider than its header",
      "| a | b |\n| --- | --- |\n| 1 | 2 | 3 |",
    ],
  ])("is true for %s", (_, text) => {
    expect(hidesTextWhenRendered(text)).toBe(true);
  });

  it("is false for markdown that shows all of itself", () => {
    const text = [
      "**bold** and [docs](https://example.com)",
      "",
      "- one",
      "- two",
      "",
      "| a | b |",
      "| --- | --- |",
      "| 1 | 2 |",
    ].join("\n");
    expect(hidesTextWhenRendered(text)).toBe(false);
  });
});

describe("looksLikeMarkdown", () => {
  it("needs two different markdown features, not one used twice", () => {
    expect(looksLikeMarkdown("**one**\n**two**\n**three**")).toBe(false);
    expect(looksLikeMarkdown("**one**\n\n- two\n- three")).toBe(true);
  });

  it("gives the same answer every time it reads a text", () => {
    // Only global patterns match here (a heading and a quote), and a global
    // pattern's `test` starts where its last call stopped.
    const text = "# Title\n\n> quoted";
    expect([1, 2, 3].map(() => looksLikeMarkdown(text))).toEqual([
      true,
      true,
      true,
    ]);
  });

  it.each([
    ["unclosed brackets", "["],
    ["unclosed image starts", "!["],
    ["escaped stars", "\\*"],
    ["escaped underscores", "\\_"],
  ])("reads a long line of %s quickly", (_, unit) => {
    // Unbounded, each of these took several seconds at this length.
    const text = unit.repeat(100_000 / unit.length);
    const before = process.cpuUsage();
    const detected = looksLikeMarkdown(text);
    const { user, system } = process.cpuUsage(before);

    expect(detected).toBe(false);
    expect((user + system) / 1000).toBeLessThan(2000);
  });
});

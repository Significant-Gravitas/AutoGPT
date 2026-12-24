import { describe, expect, it } from "vitest";
import { looksLikeMarkdown } from "./markdown-detection";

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
    ["a link's words", `**bold**\n\n[${"a".repeat(201)}](https://example.com)`],
    [
      "a link's address",
      `**bold**\n\n[docs](https://example.com/${"a".repeat(2000)})`,
    ],
    [
      "a link's title",
      `**bold**\n\n[docs](https://example.com "${"a".repeat(300)}")`,
    ],
    ["an image's words", `![${"a".repeat(201)}](https://example.com/c.png)`],
    [
      "an image's address",
      `**bold**\n\n![](https://example.com/${"a".repeat(2000)}.png)`,
    ],
    ["a run of *emphasis*", `**bold**\n\n*${"a".repeat(201)}*`],
    ["a run of _emphasis_", `**bold**\n\n_${"a".repeat(201)}_`],
  ])("finds markdown however long %s", (_, text) => {
    expect(looksLikeMarkdown(text)).toBe(true);
  });

  it("answers as the patterns it scans for would", () => {
    // Every feature text made of these characters can have, as patterns.
    const patterns = [
      /(?<!\*)\*(?!\*)(?:[^*\n]|(?<=\\)\*)+?(?<!\\)\*(?!\*)/u,
      /(?<!_)_(?!_)(?:[^_\n]|(?<=\\)_)+?(?<!\\)_(?!_)/u,
      /\[([^\]\n]+)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/u,
      /!\[([^\]\n]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/u,
      /\*\*[^*\n]+?\*\*/u,
      /__(?!_)[^_\n]+?__(?!_)/u,
      /^(?:[^\S\n\r\u2028\u2029]*[-*+]\s+\S.*)(?:\n\s*[-*+]\s+\S.*)+$/mu,
    ];
    const pieces = ["[", "]", "](", "![", "(", ")", "*", "_", "\\", "\n"];
    const random = seededRandom(18318);
    const wrong: string[] = [];
    for (let i = 0; i < 20_000; i++) {
      const parts = Array.from({ length: 1 + random(16) }, () =>
        random(4) === 0 ? [" ", '"', "a"][random(3)] : pieces[random(10)],
      );
      const text = parts.join("");
      const expected = patterns.some((pattern) => pattern.test(text));
      // The heading is the one other feature, so the answer is the text's.
      if (looksLikeMarkdown(`# Heading\n\n${text}`) !== expected) {
        wrong.push(text);
      }
    }
    expect(wrong).toEqual([]);
  });

  it.each([
    ["unclosed brackets", "["],
    ["unclosed image starts", "!["],
    ["escaped stars", "\\*"],
    ["escaped underscores", "\\_"],
    ["links with no end", "[a]("],
    ["images with no end", "![a]("],
  ])("reads a long line of %s quickly", (_, unit) => {
    // Read again from every place a feature could start, each of these took
    // from most of a second to several seconds at this length.
    const text = unit.repeat(100_000 / unit.length);
    const before = process.cpuUsage();
    const detected = looksLikeMarkdown(text);
    const { user, system } = process.cpuUsage(before);

    expect(detected).toBe(false);
    expect((user + system) / 1000).toBeLessThan(500);
  });
});

// mulberry32: the same numbers on every run.
function seededRandom(seed: number) {
  let state = seed;
  return (below: number) => {
    state = (state + 0x6d2b79f5) | 0;
    let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
    mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
    return ((mixed ^ (mixed >>> 14)) >>> 0) % below;
  };
}

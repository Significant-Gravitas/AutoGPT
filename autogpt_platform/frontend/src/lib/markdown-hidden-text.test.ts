import { fromMarkdown } from "mdast-util-from-markdown";
import { describe, expect, it, vi } from "vitest";
import { hidesTextWhenRendered } from "./markdown-hidden-text";

// The real parser, counted.
vi.mock("mdast-util-from-markdown", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("mdast-util-from-markdown")>();
  return { ...actual, fromMarkdown: vi.fn(actual.fromMarkdown) };
});

describe("hidesTextWhenRendered", () => {
  it("parses a text once however often a card asks about it", () => {
    const text = "[asked twice](https://example.com/asked-twice)";
    vi.mocked(fromMarkdown).mockClear();
    expect(hidesTextWhenRendered(text)).toBe(false);
    expect(hidesTextWhenRendered(text)).toBe(false);
    expect(fromMarkdown).toHaveBeenCalledTimes(1);
  });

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
    [
      "a definition in a quote",
      "# Title\n\n**Body**\n\n> [ref]: https://example.com/hidden",
    ],
    ["a definition in a list item", "- [ref]: https://example.com/hidden"],
    [
      "a wider row in a table in a quote",
      "> | a | b |\n> | --- | --- |\n> | 1 | 2 | 3 |",
    ],
    [
      "a title after an address in angle brackets",
      '[docs](<https://example.com/a b> "secret title")',
    ],
    ["a title over two lines", '[docs](https://example.com "one\ntwo")'],
    [
      "an image's title after an address in angle brackets",
      "![chart](<https://example.com/a b.png> 'said only on hover')",
    ],
    [
      "a code block's words after its language",
      "```js secret-note\nconst a = 1;\n```",
    ],
    [
      "a tilde code block's words after its language",
      "~~~js secret-note\nconst a = 1;\n~~~",
    ],
    [
      "an address in place of a code block's language",
      "```https://example.com/hidden\nconst a = 1;\n```",
    ],
    ["list numbers that skip", "5. Transfer\n9. Wire"],
    ["list numbers that repeat", "1. Transfer\n1. Wire"],
    ["list numbers that skip in a quote", "> 3. Transfer\n> 7. Wire"],
    [
      "list numbers that skip in a list item",
      "- Steps\n  1. Transfer\n  4. Wire",
    ],
    ["a first list number written with a zero in front", "05. Transfer"],
    ["an ordered checklist", "1. [ ] Transfer\n2. [x] Wire"],
    [
      "a word that is no language in place of a code block's language",
      "~~~secret-note\nconst a = 1;\n~~~",
    ],
    ["a wider row after a row with no pipes", "a|b\n-|-\nc\nd|e|f"],
    ["a wider row under a delimiter row with no pipes", "| a |\n:-\n| 1 | 2 |"],
    ["a wider row in lines ended by carriage returns", "a|b\r-|-\r1|2|3"],
  ])("is true for %s", (_, text) => {
    expect(hidesTextWhenRendered(text)).toBe(true);
  });

  it.each([
    [
      "markdown that shows all of itself",
      [
        "**bold** and [docs](https://example.com)",
        "",
        "- one",
        "- two",
        "",
        "| a | b |",
        "| --- | --- |",
        "| 1 | 2 |",
      ].join("\n"),
    ],
    ["a code block that names only its language", "```ts\nconst a = 1;\n```"],
    ["a checklist with bullets", "- [ ] Transfer\n- [x] Wire"],
    [
      "a code block whose language is written in capitals",
      "```TypeScript\nconst a = 1;\n```",
    ],
    ["a code block that names no language", "```\nconst a = 1;\n```"],
    ["list numbers that count up from one", "1. Transfer\n2. Wire\n3. Done"],
    ["list numbers that count up from five", "5. Transfer\n6. Wire"],
    ["list numbers that count up in a quote", "> 3) Transfer\n> 4) Wire"],
    // Raw HTML shows as written, in a table cell as anywhere.
    ["raw HTML", "| a | b |\n| - | - |\n| <!-- note --> | 2 |"],
    ["a row shorter than its header", "| a | b |\n| - | - |\n| 1 |"],
  ])("is false for %s", (_, text) => {
    expect(hidesTextWhenRendered(text)).toBe(false);
  });

  it.each([
    ["rows any of which could be a delimiter row", "-|-\n"],
    ["rows with a pipe at each end", "| 1 | 2 |\n"],
  ])("reads a long table of %s quickly", (_, row) => {
    // Read again from every row that could start a table, or parsed (the
    // parser's time grows with the square of a table's rows), each took
    // seconds at this length.
    const text = `# T\n\n**b**\n\na|b\n-|-\n${row.repeat(100_000 / row.length)}`;
    const before = process.cpuUsage();
    const hides = hidesTextWhenRendered(text);
    const { user, system } = process.cpuUsage(before);

    expect(hides).toBe(false);
    expect((user + system) / 1000).toBeLessThan(1000);
  });
});

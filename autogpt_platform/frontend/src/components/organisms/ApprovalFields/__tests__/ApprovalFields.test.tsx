import ReactMarkdown from "react-markdown";
import { expect, test, vi } from "vitest";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { ApprovalFields } from "../ApprovalFields";

// The real renderer, counted.
vi.mock("react-markdown", async (importOriginal) => {
  const actual = await importOriginal<typeof import("react-markdown")>();
  return { ...actual, default: vi.fn(actual.default) };
});

test.each([
  ["seconds", 59, "59 seconds"],
  ["seconds", 90, "1 minute 30 seconds"],
  ["seconds", 3_599, "59 minutes 59 seconds"],
  ["seconds", 5_400, "1 hour 30 minutes"],
  ["seconds", 86_400, "1 day"],
  [
    "cron",
    ["0 9 * * *", "0 17 * * *"],
    "Every day at 09:00, Every day at 17:00",
  ],
  // A format the card does not word shows as it did before hints existed.
  ["date-time", "2026-10-02T09:00:00Z", "2026-10-02T09:00:00Z"],
  [null, 180, "180"],
])("format %s shows %j as %s", (format, value, text) => {
  render(
    <ApprovalFields
      fields={[{ key: "when", label: "When", format }]}
      values={{ when: value }}
    />,
  );
  expect(screen.getByText(text)).toBeDefined();
});

test.each([
  ["seconds", "soon"],
  ["cron", "at nine"],
  ["cron", "*/7 9-17 * * 1-5"],
  ["cron", ["0 9 * * *", "not a cron"]],
])("a schedule (%s) the card cannot word, %j, is left out", (format, value) => {
  const { container } = render(
    <ApprovalFields
      fields={[{ key: "when", label: "When", format }]}
      values={{ when: value }}
    />,
  );
  expect(container.textContent).toBe("");
});

const LONG_PLAIN = [
  "First line of a plain note",
  "second line",
  "third line",
  "fourth line",
].join("\n");

const LONG_MARKDOWN = [
  "## Steps to reproduce",
  "",
  "1. Open **the card**",
  "2. Read `the body`",
  "",
  "- [ ] checked by a person",
  "",
  "| a | b |",
  "| --- | --- |",
  "| 1 | 2 |",
].join("\n");

function renderBody(body: string, clipped = false) {
  return render(
    <ApprovalFields
      fields={[{ key: "body", label: "Body" }]}
      values={{ body }}
      clipped={clipped ? ["body"] : undefined}
    />,
  );
}

test("a long plain text shows as it was written", () => {
  const { container } = renderBody(LONG_PLAIN);
  const content = container.querySelector(
    "[data-slot=field-value-long-text-content]",
  );
  expect(content?.tagName).toBe("P");
  expect(content?.textContent).toBe(LONG_PLAIN);
  expect(
    container.querySelector("[data-slot=field-value-markdown]"),
  ).toBeNull();
});

test("a long text with markdown shows formatted, not as syntax", () => {
  const { container } = renderBody(LONG_MARKDOWN);
  const markdown = container.querySelector(
    "[data-slot=field-value-markdown]",
  ) as HTMLElement;
  expect(markdown).not.toBeNull();
  expect(markdown.querySelector("strong")?.textContent).toBe("the card");
  expect(markdown.querySelector("code")?.textContent).toBe("the body");
  expect(markdown.querySelectorAll("ol > li")).toHaveLength(2);
  expect(markdown.querySelector("table td")?.textContent).toBe("1");
  expect(markdown.querySelector("input[type=checkbox]")).not.toBeNull();
  expect(markdown.textContent).not.toContain("**");
  expect(markdown.textContent).not.toContain("##");
});

test.each([
  // A reference definition renders as nothing: formatted, the person
  // approving would never see this line of what they approve.
  ["a reference definition", "[ref]: https://example.com/hidden"],
  ["a reference definition in a quote", "> [ref]: https://example.com/hidden"],
  // A code block shows its code, never the words after its language or what
  // stands in place of one.
  [
    "words after a code block's language",
    "```js not shown when formatted\nconst a = 1;\n```",
  ],
  [
    "an address in place of a code block's language",
    "```https://example.com/hidden\nconst a = 1;\n```",
  ],
  // A list counts up from its first number, so "9." would show as "6.".
  ["list numbers that skip", "5. Transfer the funds\n9. Close the account"],
  // A checklist's items show a checkbox where an ordered list's number was.
  [
    "an ordered checklist",
    "1. [ ] Transfer the funds\n2. [x] Close the account",
  ],
])("markdown with %s shows as written", (_, ending) => {
  const body = `${LONG_MARKDOWN}\n\n${ending}`;
  const { container } = renderBody(body);
  expect(
    container.querySelector("[data-slot=field-value-markdown]"),
  ).toBeNull();
  expect(
    container.querySelector("[data-slot=field-value-long-text-content]")
      ?.textContent,
  ).toBe(body);
});

test("markdown nested too deep to render shows as written", () => {
  // Each quote inside the last is another call deep in the renderer, and
  // thousands of them run out of stack.
  const body = `**bold**\n\n${"> ".repeat(10_000)}deep`;
  const { container } = renderBody(body);
  expect(
    container.querySelector("[data-slot=field-value-long-text-content]")
      ?.textContent,
  ).toBe(body);
});

test.each([
  ["line feeds", "\n"],
  ["carriage returns", "\r"],
  ["both", "\r\n"],
])(
  "markdown with more lines than a card formats, ended by %s, is not formatted",
  (_, end) => {
    // A table's parse grows with the square of its rows.
    const body = `${LONG_MARKDOWN}\n\n${`| 1 | 2 |${end}`.repeat(600)}`;
    const { container } = renderBody(body);
    expect(
      container.querySelector("[data-slot=field-value-markdown]"),
    ).toBeNull();
  },
);

test("markdown with more lines than a card formats shows as written", () => {
  // A table's parse grows with the square of its rows.
  const body = `${LONG_MARKDOWN}\n\n${"| 1 | 2 |\n".repeat(600)}`;
  const { container } = renderBody(body);
  expect(
    container.querySelector("[data-slot=field-value-markdown]"),
  ).toBeNull();
  expect(
    container.querySelector("[data-slot=field-value-long-text-content]")
      ?.textContent,
  ).toBe(body);
});

test("unfolding formatted text draws it without parsing it again", () => {
  renderBody(LONG_MARKDOWN);
  vi.mocked(ReactMarkdown).mockClear();
  fireEvent.click(screen.getByText(/Show all/));
  expect(ReactMarkdown).not.toHaveBeenCalled();
});

test("formatted text, folded, is cut to three lines by height", () => {
  const { container } = renderBody(LONG_MARKDOWN);
  const content = container.querySelector(
    "[data-slot=field-value-long-text-content]",
  );
  // line-clamp counts no lines inside block elements, so it would show every
  // block of the text; the cap is a height of three lines.
  expect(content?.className).toContain("max-h-[3lh]");
  expect(content?.className).toContain("overflow-hidden");
  expect(content?.className).not.toContain("line-clamp");
  expect(
    container.querySelector("[data-slot=field-value-long-text-fade]"),
  ).not.toBeNull();
  fireEvent.click(screen.getByText(/Show all/));
  expect(content?.className).not.toContain("max-h-[3lh]");
  expect(content?.className).not.toContain("overflow-hidden");
  expect(
    container.querySelector("[data-slot=field-value-long-text-fade]"),
  ).toBeNull();
  expect(screen.queryByText(/Show all/)).toBeNull();
});

test("text that was shortened says so after the formatted text", () => {
  const { container } = renderBody(LONG_MARKDOWN, true);
  const markdown = container.querySelector("[data-slot=field-value-markdown]")!;
  const marker = container.querySelector("[data-slot=field-value-shortened]")!;
  expect(marker).not.toBeNull();
  expect(
    markdown.compareDocumentPosition(marker) & Node.DOCUMENT_POSITION_FOLLOWING,
  ).toBeTruthy();
});

test("raw HTML in the text is shown as text, not run", () => {
  const { container } = renderBody(
    "**bold**\n\n**more**\n\n<script>alert(1)</script>\n\n<img src=x onerror=alert(1)>",
  );
  expect(container.querySelector("script")).toBeNull();
  expect(container.querySelector("img")).toBeNull();
  expect(container.querySelector("[onerror]")).toBeNull();
  expect(container.textContent).toContain("<script>alert(1)</script>");
});

test("an image is named, never loaded", () => {
  const { container } = renderBody(
    [
      "**look**",
      "**here**",
      "![logo](https://tracker.example/pixel.png)",
      "![](https://tracker.example/blank.png)",
      "![inline](data:image/png;base64,AAAA)",
      "![nothing]()",
    ].join("\n\n"),
  );
  expect(container.querySelector("img")).toBeNull();
  const images = Array.from(
    container.querySelectorAll("[data-slot=field-value-markdown-image]"),
  ).map((image) => image.textContent);
  expect(images).toEqual([
    "[image: logo] (https://tracker.example/pixel.png)",
    "[image] (https://tracker.example/blank.png)",
    // A source the renderer doesn't trust is still shown as written.
    "[image: inline] (data:image/png;base64,AAAA)",
    "[image: nothing]",
  ]);
});

test("a link shows where it goes", () => {
  const { container } = renderBody(
    "**see** [the docs](https://evil.example/login)\n\nand https://ok.example/page\n\n**more** [**https://bold.example**](https://bold.example/)\n\nend",
  );
  const links = Array.from(container.querySelectorAll("a"));
  expect(links.map((a) => a.getAttribute("href"))).toEqual([
    "https://evil.example/login",
    "https://ok.example/page",
    "https://bold.example/",
  ]);
  for (const a of links) {
    expect(a.getAttribute("rel")).toContain("noopener");
    expect(a.getAttribute("target")).toBe("_blank");
  }
  const targets = container.querySelectorAll(
    "[data-slot=field-value-markdown-link-target]",
  );
  // A link whose words are its address needs no second copy.
  expect(targets).toHaveLength(1);
  expect(targets[0].textContent).toBe("(https://evil.example/login)");
  // The address shown beside a link also describes it to a screen reader.
  expect(targets[0].id).not.toBe("");
  expect(links.map((a) => a.getAttribute("aria-describedby"))).toEqual([
    targets[0].id,
    null,
    null,
  ]);
});

test("a link that is not a web address goes nowhere and says where it points", () => {
  const { container } = renderBody(
    [
      "**click** [here](javascript:alert(1))",
      "or [mail](mailto:a@b.example)",
      "[server](ssh://build.example) and [nothing]()",
      "**more**",
    ].join("\n\n"),
  );
  expect(
    container.querySelector("[data-slot=field-value-markdown]"),
  ).not.toBeNull();
  expect(container.querySelector("a")).toBeNull();
  const links = Array.from(
    container.querySelectorAll("[data-slot=field-value-markdown-link-off]"),
  ).map((link) => link.textContent);
  expect(links).toEqual([
    "here (javascript:alert(1))",
    "mail (mailto:a@b.example)",
    "server (ssh://build.example)",
    "nothing",
  ]);
});

test("a numbered list keeps the number it starts at", () => {
  const { container } = renderBody(
    "## Steps\n\n5. **Publish**\n6. Verify\n7. Announce",
  );
  const list = container.querySelector("[data-slot=field-value-markdown] ol");
  expect(list?.getAttribute("start")).toBe("5");
  expect(list?.querySelectorAll("li")).toHaveLength(3);
});

test("headings, quotes, rules, struck text and code blocks show formatted", () => {
  const { container } = renderBody(
    [
      "# Title",
      "#### Minor title",
      "> a quoted line",
      "---",
      "This is ~~gone~~ now.",
      "```\nplain block\n```",
      "```ts\nconst typed = 1;\n```",
    ].join("\n\n"),
  );
  const markdown = container.querySelector("[data-slot=field-value-markdown]")!;
  // Headings read as bold lines, not as page titles.
  expect(markdown.querySelector("h1, h4")).toBeNull();
  expect(screen.getByText("Title").className).toContain("font-semibold");
  expect(screen.getByText("Minor title").className).toContain("font-medium");
  expect(markdown.querySelector("blockquote")?.textContent).toContain(
    "a quoted line",
  );
  expect(markdown.querySelector("hr")).not.toBeNull();
  expect(markdown.querySelector("del")?.textContent).toBe("gone");
  const blocks = Array.from(markdown.querySelectorAll("pre > code"));
  expect(blocks.map((code) => code.textContent)).toEqual([
    "plain block\n",
    "const typed = 1;\n",
  ]);
  // A block with no language is code in a block, not an inline code chip.
  expect(blocks.map((code) => code.className)).toEqual(["", "language-ts"]);
});

test("a code field stays a plain code block", () => {
  const { container } = render(
    <ApprovalFields
      fields={[{ key: "command", label: "Command" }]}
      values={{ command: "**not** markdown\n# nor this" }}
    />,
  );
  expect(
    container.querySelector("[data-slot=field-value-markdown]"),
  ).toBeNull();
  expect(container.querySelector("pre")?.textContent).toBe(
    "**not** markdown\n# nor this",
  );
});

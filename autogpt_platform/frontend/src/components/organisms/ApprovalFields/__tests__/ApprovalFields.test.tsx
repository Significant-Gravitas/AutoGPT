import { expect, test } from "vitest";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { ApprovalFields } from "../ApprovalFields";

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
  // Anything the card cannot word shows as it did before hints existed.
  ["seconds", "soon", "soon"],
  ["cron", "at nine", "at nine"],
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

test("formatted text keeps the clamp and the Show all button", async () => {
  const { container } = renderBody(LONG_MARKDOWN);
  const content = container.querySelector(
    "[data-slot=field-value-long-text-content]",
  );
  expect(content?.className).toContain("line-clamp-3");
  fireEvent.click(screen.getByText(/Show all/));
  expect(content?.className).not.toContain("line-clamp-3");
  expect(screen.queryByText(/Show all/)).toBeNull();
});

test("text that was shortened says so after the formatted text", () => {
  const { container } = renderBody(LONG_MARKDOWN, true);
  expect(
    container.querySelector("[data-slot=field-value-shortened]"),
  ).not.toBeNull();
});

test("raw HTML in the text is shown as text, not run", () => {
  const { container } = renderBody(
    "**bold**\n\n**more**\n\n<script>alert(1)</script>\n\n<img src=x onerror=alert(1)>",
  );
  expect(container.querySelector("script")).toBeNull();
  expect(container.querySelector("img")).toBeNull();
  expect(container.querySelector("[onerror]")).toBeNull();
});

test("an image is named, never loaded", () => {
  const { container } = renderBody(
    "**look**\n\n**here**\n\n![logo](https://tracker.example/pixel.png)",
  );
  expect(container.querySelector("img")).toBeNull();
  const image = container.querySelector(
    "[data-slot=field-value-markdown-image]",
  );
  expect(image?.textContent).toContain("logo");
  expect(image?.textContent).toContain("https://tracker.example/pixel.png");
});

test("a link shows where it goes", () => {
  const { container } = renderBody(
    "**see** [the docs](https://evil.example/login)\n\nand https://ok.example/page\n\n**more**\n\nend",
  );
  const links = Array.from(container.querySelectorAll("a"));
  expect(links.map((a) => a.getAttribute("href"))).toEqual([
    "https://evil.example/login",
    "https://ok.example/page",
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
});

test("a link that is not a web address goes nowhere", () => {
  const { container } = renderBody(
    "**click** [here](javascript:alert(1))\n\nor [mail](mailto:a@b.example)\n\n**more**\n\nend",
  );
  expect(
    container.querySelector("[data-slot=field-value-markdown]"),
  ).not.toBeNull();
  expect(container.querySelector("a")).toBeNull();
  expect(container.textContent).toContain("mail (mailto:a@b.example)");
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

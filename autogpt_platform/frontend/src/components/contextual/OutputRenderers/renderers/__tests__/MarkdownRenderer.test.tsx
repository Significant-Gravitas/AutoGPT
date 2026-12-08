import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { markdownRenderer } from "../MarkdownRenderer";
import { globalRegistry, OutputItem } from "../../index";

function renderMarkdown(markdown: string) {
  return render(
    <>
      {markdownRenderer.render(markdown, {
        mimeType: "text/markdown",
        filename: "notes.md",
      })}
    </>,
  ).container;
}

// KaTeX keeps the TeX source in a MathML annotation, so prose assertions have to
// read the document with the rendered formulas taken out.
function proseOf(container: HTMLElement): string {
  const copy = container.cloneNode(true) as HTMLElement;
  copy.querySelectorAll(".katex").forEach((node) => node.remove());
  return copy.textContent ?? "";
}

function texOf(container: HTMLElement): string[] {
  return Array.from(
    container.querySelectorAll('annotation[encoding="application/x-tex"]'),
  ).map((node) => node.textContent ?? "");
}

describe("MarkdownRenderer math", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders inline $…$ math through KaTeX", () => {
    const container = renderMarkdown(
      "The condition is $\\deg(\\text{num}) \\geq \\deg(\\text{den})$ here.",
    );

    expect(container.querySelector(".katex")).toBeTruthy();
    expect(texOf(container)).toEqual([
      "\\deg(\\text{num}) \\geq \\deg(\\text{den})",
    ]);
    expect(proseOf(container)).toBe("The condition is  here.");
  });

  it("still renders display $$…$$ math", () => {
    const container = renderMarkdown("Result:\n\n$$\n\\frac{1}{s+1}\n$$\n");

    expect(container.querySelector(".katex-display")).toBeTruthy();
    expect(texOf(container)).toEqual(["\\frac{1}{s+1}"]);
  });

  it("leaves two currency amounts in one sentence as literal text", () => {
    const container = renderMarkdown("$5 and $10 buys lunch.");

    expect(container.querySelector(".katex")).toBeNull();
    expect(proseOf(container)).toBe("$5 and $10 buys lunch.");
  });

  it("renders the math and keeps the price in a sentence holding both", () => {
    const container = renderMarkdown("It costs $5 to compute $(s+1)^{2}$ now.");

    expect(texOf(container)).toEqual(["(s+1)^{2}"]);
    expect(proseOf(container)).toBe("It costs $5 to compute  now.");
  });

  it("keeps digit-leading math with LaTeX syntax as math", () => {
    const container = renderMarkdown("Growth follows $5x^2$ exactly.");

    expect(texOf(container)).toEqual(["5x^2"]);
    expect(proseOf(container)).toBe("Growth follows  exactly.");
  });

  it("leaves dollars inside a fenced code block untouched", () => {
    const container = renderMarkdown("```bash\necho $5 and $10\n```\n");

    expect(container.querySelector(".katex")).toBeNull();
    expect(container.querySelector("code")?.textContent).toContain(
      "echo $5 and $10",
    );
  });
});

describe("MarkdownRenderer images", () => {
  afterEach(() => {
    cleanup();
  });

  it("embeds an image whose URL is a video file as a video player", () => {
    const container = renderMarkdown("![Clip](https://example.com/clip.mp4)");

    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("video source")?.getAttribute("src")).toBe(
      "https://example.com/clip.mp4",
    );
  });

  it("loads nothing from YouTube for an image whose URL is a YouTube video until consent", () => {
    const container = renderMarkdown(
      "![Talk](https://www.youtube.com/watch?v=dQw4w9WgXcQ)",
    );

    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("iframe")).toBeNull();
  });

  it("renders any other image as an image", () => {
    const container = renderMarkdown("![Cat](https://example.com/cat.png)");

    const image = container.querySelector("img");
    expect(image?.getAttribute("src")).toBe("https://example.com/cat.png");
    expect(image?.getAttribute("alt")).toBe("Cat");
    expect(container.querySelector("video, iframe")).toBeNull();
  });
});

describe("MarkdownRenderer elements", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders small headings, rules and strikethrough", () => {
    const container = renderMarkdown(
      "#### Fourth\n\n##### Fifth\n\n---\n\nThis is ~~gone~~ now.",
    );

    expect(container.querySelector("h4")?.textContent).toBe("Fourth");
    expect(container.querySelector("h5")?.textContent).toBe("Fifth");
    expect(container.querySelector("hr")).toBeTruthy();
    expect(container.querySelector("del")?.textContent).toBe("gone");
  });
});

describe("MarkdownRenderer detection", () => {
  it("reads a long run of blank lines as plain text", () => {
    const before = process.cpuUsage();
    const detected = markdownRenderer.canRender(`${"\n".repeat(180_000)}x`);
    const { user, system } = process.cpuUsage(before);

    expect(detected).toBe(false);
    expect((user + system) / 1000).toBeLessThan(1000);
  });
});

describe("MarkdownRenderer detection across outputs", () => {
  afterEach(() => {
    cleanup();
  });

  // Each output matches exactly two detection patterns, so a pattern that
  // remembers its previous match drops it below the threshold.
  const outputs = [
    { text: "# Weekly summary\n\n> Revenue grew this week.", element: "h1" },
    { text: "- First finding in `config`\n- Second finding", element: "ul" },
    { text: "1. **Plan** the release\n2. Ship it", element: "ol" },
    {
      text: "| Name | Score |\n|---|---|\n| Ada | 3 |",
      element: "table",
    },
  ];

  it.each(outputs)(
    "renders $element output as markdown every time it is shown",
    ({ text, element }) => {
      for (let shown = 1; shown <= 4; shown++) {
        const renderer = globalRegistry.getRenderer(text);
        const { container } = render(
          <OutputItem value={text} renderer={renderer!} />,
        );

        expect(
          [renderer?.name, container.querySelector(element) !== null],
          `output shown ${shown} times`,
        ).toEqual(["MarkdownRenderer", true]);
        cleanup();
      }
    },
  );
});

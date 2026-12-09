import { cleanup, render, waitFor } from "@/tests/integrations/test-utils";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import { afterEach, describe, expect, it, vi } from "vitest";
import { InterviewSurfaceContext } from "../../InterviewSurfaceContext";
import { MessagePartRenderer } from "../MessagePartRenderer";

type Part = UIMessage<unknown, UIDataTypes, UITools>["parts"][number];

const IMAGE = "![logo](https://img.example/logo.png)";
const DIAGRAM = "```mermaid\ngraph TD\n  A-->B\n```";
const LINK = "[our shop](https://link.example/shop)";
const HTML =
  '<img src="https://img.example/raw.png"><iframe src="https://frame.example/"></iframe>';
const CODE = "```js\nconsole.log('hi')\n```";
const BOLD = "**Hand-poured** candles";

const REPLY = [IMAGE, DIAGRAM, LINK, HTML, CODE, BOLD].join("\n\n");

function renderText(text: string, isInterview: boolean) {
  const part = { type: "text", text } as unknown as Part;
  return render(
    <InterviewSurfaceContext value={isInterview}>
      <MessagePartRenderer part={part} messageID="m1" partIndex={0} />
    </InterviewSurfaceContext>,
  );
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("an interview's messages", () => {
  it("show every character as typed, with no element made from them", () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    const { container } = renderText(REPLY, true);

    const text = container.textContent ?? "";
    for (const literal of [IMAGE, LINK, HTML, BOLD, "```mermaid", "```js"]) {
      expect(text).toContain(literal);
    }
    expect(
      container.querySelectorAll(
        "img, svg, iframe, a, video, pre, code, strong, [data-streamdown]",
      ),
    ).toHaveLength(0);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("keep their line breaks", () => {
    const { container } = renderText("First line\nSecond line", true);

    const paragraph = container.querySelector("p");
    expect(paragraph?.textContent).toBe("First line\nSecond line");
    expect(paragraph?.className).toContain("whitespace-pre-wrap");
  });
});

describe("an ordinary chat's messages", () => {
  it("are still formatted", async () => {
    const { container } = renderText(`${LINK}\n\n${CODE}`, false);

    await waitFor(
      () => {
        expect(
          container.querySelector('[data-streamdown="link"]'),
        ).not.toBeNull();
        expect(
          container.querySelector('[data-streamdown="code-block"]'),
        ).not.toBeNull();
      },
      { timeout: 5000 },
    );
    expect(container.textContent).not.toContain(LINK);
  });
});

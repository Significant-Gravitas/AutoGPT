import { KnownPicturesOnly } from "@/providers/known-pictures/known-pictures";
import { cleanup, render, waitFor } from "@testing-library/react";
import type { UIMessage } from "ai";
import { afterEach, describe, expect, it } from "vitest";
import { Message, MessageResponse } from "../Message";

const FILE =
  "/api/proxy/api/workspace/files/0f8fad5b-d9cb-469f-a165-70867728950e/download";
const OUTSIDE = "https://pictures.example/a.png";

async function renderBubble(
  markdown: string,
  { from = "assistant", shared = false }: Options = {},
) {
  const bubble = (
    <Message from={from}>
      <MessageResponse>{markdown}</MessageResponse>
    </Message>
  );
  const { container } = render(
    shared ? <KnownPicturesOnly>{bubble}</KnownPicturesOnly> : bubble,
  );
  await waitFor(() => expect(container.textContent).toContain("Look"));
  return container;
}

interface Options {
  from?: UIMessage["role"];
  shared?: boolean;
}

function addressesDrawn(container: HTMLElement) {
  return Array.from(container.querySelectorAll("img"), (image) =>
    image.getAttribute("src"),
  );
}

afterEach(cleanup);

describe.each(["user", "assistant"] as const)("images in the %s's", (from) => {
  it("message are files kept here or another site's", async () => {
    const container = await renderBubble(
      `Look ![chart](${FILE}) ![cat](${OUTSIDE}) ![page](/anything?x=1)`,
      { from },
    );
    expect(addressesDrawn(container)).toEqual([FILE, OUTSIDE]);
    expect(container.textContent).toContain("page");
    expect(container.innerHTML).not.toContain("/anything");
  });

  it("message on a shared page are files kept here, and links", async () => {
    const container = await renderBubble(
      `Look ![chart](${FILE}) ![cat](${OUTSIDE}) ![video:clip](${OUTSIDE}) ![page](/anything?x=1)`,
      { from, shared: true },
    );
    expect(addressesDrawn(container)).toEqual([FILE]);
    expect(container.querySelector("video")).toBeNull();
    const links = Array.from(
      container.querySelectorAll('[data-streamdown="link"]'),
      (link) => link.textContent,
    );
    expect(links).toEqual(["cat", "clip"]);
    expect(container.innerHTML).not.toContain("/anything");
  });
});

describe("images Otto writes as HTML", () => {
  it("follow the same rule, with no other address offered", async () => {
    const container = await renderBubble(
      `Look\n\n<picture><source srcset="/anything?x=1"><img src="${FILE}" alt="chart"></picture>\n\n<img src="/anything?x=2" alt="page">`,
    );
    expect(addressesDrawn(container)).toEqual([FILE]);
    expect(container.querySelector("source")).toBeNull();
    expect(container.innerHTML).not.toContain("/anything");
  });

  it.each([
    `<code><img src="${OUTSIDE}" alt="cat"></code>`,
    `<pre><code class="language-text"><b><img src="${OUTSIDE}" alt="cat"></b></code></pre>`,
    `<pre><code class="language-mermaid"><img src="${OUTSIDE}" alt="cat"></code></pre>`,
  ])("are links on a shared page wherever they stand: %s", async (html) => {
    const container = await renderBubble(`Look\n\n${html}`, { shared: true });
    expect(addressesDrawn(container)).toEqual([]);
  });

  it("don't put a link in a link", async () => {
    const container = await renderBubble(
      `Look [![cat](${OUTSIDE})](https://example.com/cat)`,
      { shared: true },
    );
    expect(container.querySelectorAll('[data-streamdown="link"]')).toHaveLength(
      1,
    );
    expect(container.textContent).toContain("cat");
  });
});

describe("diagrams on a shared page", () => {
  const PLAIN = "graph TD\n  A[Look]-->B";

  async function shows(diagram: string, shared: boolean) {
    const container = await renderBubble(
      `Look\n\n\`\`\`mermaid\n${diagram}\n\`\`\``,
      { shared },
    );
    const block = await waitFor(() => {
      const found = container.querySelector(
        '[data-streamdown="mermaid-block"], [data-streamdown="code-block"]',
      );
      expect(found).not.toBeNull();
      return found;
    });
    const kind = block?.getAttribute("data-streamdown");
    cleanup();
    return kind === "mermaid-block" ? "drawn" : "text";
  }

  it.each([
    [`flowchart TD\n  A@{ img: "${OUTSIDE}" }`],
    ["flowchart TD\n  A@{ img: 'x' }"],
    ["graph TD\n  A-->B\n  classDef c fill:URL(#a)"],
    ["graph TD\n  A-->B\n  classDef c fill:u\\72l(#a)"],
    [`graph TD\n  A["&#x68;ttps"]-->B`],
    ["graph TD\n  A-->B\n  click A 'http:pictures.example'"],
    [
      `graph TD\n  A["<img src='https#58;#47;#47;pictures.example#47;a.png'>"]-->B`,
    ],
    [`graph TD\n  A["<img src='https#colon;#sol;#sol;pictures.example'>"]-->B`],
    [`graph TD\n  A["<img src='http#x3a;pictures.example'>"]-->B`],
  ])("show as text when they may load something: %s", async (diagram) => {
    expect(await shows(diagram, true)).toBe("text");
    expect(await shows(diagram, false)).toBe("drawn");
  });

  it("are drawn otherwise", async () => {
    expect(await shows(PLAIN, true)).toBe("drawn");
  });
});

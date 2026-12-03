import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { captureFrameDocuments } from "@/tests/integrations/sandboxed-frame";
import { SandboxedHtmlFrame } from "../SandboxedHtmlFrame";

const SHARE_TOKEN = "share-token-0123456789abcdef";

describe("SandboxedHtmlFrame", () => {
  let initialPath: string;

  beforeEach(() => {
    initialPath = window.location.pathname;
    window.history.pushState({}, "", `/share/chat/${SHARE_TOKEN}`);
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    window.history.pushState({}, "", initialPath);
  });

  it("loads the document from a blob URL, never srcdoc, with no referrer", async () => {
    const frames = captureFrameDocuments();

    render(
      <SandboxedHtmlFrame
        html="<html><head></head><body><script>fetch(document.baseURI)</script></body></html>"
        title="Preview"
      />,
    );

    const iframe = await screen.findByTitle("Preview");
    expect(iframe.hasAttribute("srcdoc")).toBe(false);
    expect(iframe.getAttribute("src")).toMatch(/^blob:/);
    expect(iframe.getAttribute("src")).not.toContain(SHARE_TOKEN);
    expect(iframe.getAttribute("sandbox")).toBe("allow-scripts");
    expect(iframe.getAttribute("referrerpolicy")).toBe("no-referrer");

    const blob = frames.createObjectURL.mock.calls[0][0] as Blob;
    expect(blob.type).toBe("text/html;charset=utf-8");

    const document = await frames.readFrame(iframe);
    expect(document).toContain('<meta name="referrer" content="no-referrer">');
    expect(document).toContain(`<base href="${window.location.origin}/">`);
    expect(document).toContain("fetch(document.baseURI)");
    expect(document).not.toContain(SHARE_TOKEN);
    expect(document).not.toContain("/share/chat");
  });

  it("wraps a fragment without a head in a full document", async () => {
    const frames = captureFrameDocuments();

    render(<SandboxedHtmlFrame html="<h1>Hi</h1>" title="Preview" />);

    const document = await frames.readFrame(
      await screen.findByTitle("Preview"),
    );
    expect(document).toBe(
      `<!doctype html><html><head><meta name="referrer" content="no-referrer"><base href="${window.location.origin}/"></head><body><h1>Hi</h1></body></html>`,
    );
  });

  it("preserves a base URL set by the artifact", async () => {
    const frames = captureFrameDocuments();
    const base = '<base href="https://cdn.example.com/assets/">';

    render(
      <SandboxedHtmlFrame
        html={`<head>${base}</head><img src="photo.png">`}
        title="Preview"
      />,
    );

    const document = await frames.readFrame(
      await screen.findByTitle("Preview"),
    );
    expect(document).toContain(base);
    expect(document).not.toContain(window.location.origin);
  });

  it.each([
    "//cdn.example.com/assets/",
    "/assets/",
    `${window.location.protocol}/assets/`,
  ])(
    "resolves a relative artifact base (%s) without the page path",
    async (href) => {
      const frames = captureFrameDocuments();
      render(
        <SandboxedHtmlFrame
          html={`<head><base href="${href}" target="_blank"></head><img src="photo.png">`}
          title="Preview"
        />,
      );

      const source = await frames.readFrame(
        await screen.findByTitle("Preview"),
      );
      const parsed = new DOMParser().parseFromString(source, "text/html");
      expect(parsed.querySelector("base[href]")?.getAttribute("href")).toBe(
        new URL(href, window.location.origin).href,
      );
      expect(parsed.querySelector("base[target]")?.getAttribute("target")).toBe(
        "_blank",
      );
      expect(source).not.toContain(SHARE_TOKEN);
    },
  );

  it("revokes the old blob URL when the HTML changes and on unmount", async () => {
    const frames = captureFrameDocuments();

    const { rerender, unmount } = render(
      <SandboxedHtmlFrame html="<p>first</p>" title="Preview" />,
    );
    const firstSrc = (await screen.findByTitle("Preview")).getAttribute("src");

    rerender(<SandboxedHtmlFrame html="<p>second</p>" title="Preview" />);
    const secondFrame = await screen.findByTitle("Preview");
    expect(await frames.readFrame(secondFrame)).toContain("second");
    expect(secondFrame.getAttribute("src")).not.toBe(firstSrc);
    expect(frames.revokeObjectURL).toHaveBeenCalledWith(firstSrc);

    const secondSrc = secondFrame.getAttribute("src");
    unmount();
    expect(frames.revokeObjectURL).toHaveBeenCalledWith(secondSrc);
  });
});

import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { READY } from "@/lib/share/preview-page";
import { PreviewsOnOwnPage } from "../PreviewsOnOwnPage";
import { SandboxedHtmlFrame } from "../SandboxedHtmlFrame";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function renderPreview(html: string) {
  const view = render(<SandboxedHtmlFrame html={html} title="Preview" />, {
    wrapper: PreviewsOnOwnPage,
  });
  const frame = screen.getByTitle<HTMLIFrameElement>("Preview");
  const preview = { postMessage: vi.fn() };
  Object.defineProperty(frame, "contentWindow", { value: preview });
  return { ...view, frame, preview };
}

function say(data: unknown, source: unknown) {
  const event = new MessageEvent("message", { data });
  Object.defineProperty(event, "source", { value: source });
  window.dispatchEvent(event);
}

describe("SandboxedHtmlFrame on a shared page", () => {
  it("loads a page of its own, whose address says nothing about the preview", () => {
    const createObjectURL = vi.spyOn(URL, "createObjectURL");
    const { frame } = renderPreview("<h1>Hi</h1>");

    expect(frame.getAttribute("src")).toBe("/api/shared-preview");
    expect(frame.getAttribute("sandbox")).toBe("allow-scripts");
    expect(frame.getAttribute("referrerpolicy")).toBe("no-referrer");
    expect(createObjectURL).not.toHaveBeenCalled();
  });

  it("gives that page the document when it asks, once", () => {
    const { preview } = renderPreview("<h1>Hi</h1>");
    expect(preview.postMessage).not.toHaveBeenCalled();

    say(READY, preview);
    say(READY, preview);

    expect(preview.postMessage).toHaveBeenCalledTimes(1);
    expect(preview.postMessage).toHaveBeenCalledWith(
      {
        html: `<!doctype html><html><head><meta name="referrer" content="no-referrer"><base href="${window.location.origin}/"></head><body><h1>Hi</h1></body></html>`,
      },
      "*",
    );
  });

  it("takes a new frame for another document", () => {
    const { frame, preview, rerender } = renderPreview("<h1>Hi</h1>");
    say(READY, preview);
    rerender(<SandboxedHtmlFrame html="<h1>Again</h1>" title="Preview" />);

    const next = screen.getByTitle("Preview");
    expect(next).not.toBe(frame);
    const second = { postMessage: vi.fn() };
    Object.defineProperty(next, "contentWindow", { value: second });
    say(READY, preview);
    say(READY, second);
    expect(preview.postMessage).toHaveBeenCalledTimes(1);
    expect(second.postMessage.mock.calls[0][0].html).toContain("Again");
  });

  it("says nothing of the page's address, which holds the share token", () => {
    const path = window.location.pathname;
    window.history.pushState({}, "", "/share/chat/share-token-abc123");
    try {
      const { preview } = renderPreview("<img src='a.png'>");
      say(READY, preview);
      const { html } = preview.postMessage.mock.calls[0][0];
      expect(html).toContain("a.png");
      expect(html).not.toContain("share-token-abc123");
    } finally {
      window.history.pushState({}, "", path);
    }
  });

  it("answers no other window, no other message, and nobody once it's gone", () => {
    const { preview, unmount } = renderPreview("<h1>Hi</h1>");
    const other = { postMessage: vi.fn() };

    say(READY, other);
    say(READY, null);
    say("something else", preview);
    unmount();
    say(READY, preview);

    expect(preview.postMessage).not.toHaveBeenCalled();
    expect(other.postMessage).not.toHaveBeenCalled();
  });
});

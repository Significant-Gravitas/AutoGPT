import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SandboxedHtmlFrame } from "../SandboxedHtmlFrame";

const SHARE_TOKEN = "share-token-0123456789abcdef";
const READY = "shared-preview-ready";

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

function renderPreview(html: string) {
  const view = render(<SandboxedHtmlFrame html={html} title="Preview" />);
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

    expect(screen.getByTitle("Preview")).not.toBe(frame);
    say(READY, preview);
    expect(preview.postMessage).toHaveBeenCalledTimes(1);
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

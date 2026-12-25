import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { captureFrameDocuments } from "@/tests/integrations/sandboxed-frame";
import { htmlRenderer } from "../HTMLRenderer";

describe("HTMLRenderer", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("renders text/html content in a sandboxed blob iframe with no referrer", async () => {
    captureFrameDocuments();
    render(
      <>
        {htmlRenderer.render("<h1>Hi</h1>", {
          mimeType: "text/html",
          filename: "page.html",
        })}
      </>,
    );
    const iframe = await screen.findByTitle("HTML preview");
    expect(iframe.getAttribute("sandbox")).toBe("allow-scripts");
    expect(iframe.hasAttribute("srcdoc")).toBe(false);
    expect(iframe.getAttribute("src")).toMatch(/^blob:/);
    expect(iframe.getAttribute("referrerpolicy")).toBe("no-referrer");
  });

  it("injects the fragment-link interceptor into the document (regression)", async () => {
    const frames = captureFrameDocuments();
    render(
      <>
        {htmlRenderer.render(
          '<html><head></head><body><a href="#x">x</a><div id="x">x</div></body></html>',
          { mimeType: "text/html", filename: "page.html" },
        )}
      </>,
    );
    const srcdoc = await frames.readFrame(
      await screen.findByTitle("HTML preview"),
    );
    expect(srcdoc).toContain("__fragmentLinkInterceptor");
    expect(srcdoc).toContain('a[href^="#"]');
    expect(srcdoc).toContain("scrollIntoView");
  });

  it("canRender recognises text/html mime type and .html/.htm filenames", () => {
    expect(
      htmlRenderer.canRender("<h1>Hi</h1>", { mimeType: "text/html" }),
    ).toBe(true);
    expect(
      htmlRenderer.canRender("<h1>Hi</h1>", { filename: "report.html" }),
    ).toBe(true);
    expect(
      htmlRenderer.canRender("<h1>Hi</h1>", { filename: "report.htm" }),
    ).toBe(true);
    expect(
      htmlRenderer.canRender("<h1>Hi</h1>", { mimeType: "text/plain" }),
    ).toBe(false);
  });
});

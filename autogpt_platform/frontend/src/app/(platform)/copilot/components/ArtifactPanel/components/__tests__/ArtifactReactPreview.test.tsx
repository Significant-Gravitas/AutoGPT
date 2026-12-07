import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { captureFrameDocuments } from "@/tests/integrations/sandboxed-frame";
import { ArtifactReactPreview } from "../ArtifactReactPreview";
import {
  buildReactArtifactSrcDoc,
  collectPreviewStyles,
  transpileReactArtifactSource,
} from "../reactArtifactPreview";

vi.mock("../reactArtifactPreview", () => ({
  buildReactArtifactSrcDoc: vi.fn(),
  collectPreviewStyles: vi.fn(),
  transpileReactArtifactSource: vi.fn(),
}));

describe("ArtifactReactPreview", () => {
  beforeEach(() => {
    vi.mocked(collectPreviewStyles).mockReturnValue("<style>preview</style>");
    vi.mocked(buildReactArtifactSrcDoc).mockReturnValue(
      "<html><head></head><body>preview</body></html>",
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders an iframe preview after transpilation succeeds", async () => {
    const frames = captureFrameDocuments();
    vi.mocked(transpileReactArtifactSource).mockResolvedValue(
      "module.exports.default = function Artifact() { return null; };",
    );

    const { container } = render(
      <ArtifactReactPreview
        source="export default function Artifact() { return null; }"
        title="Artifact.tsx"
      />,
    );

    await waitFor(() => {
      expect(buildReactArtifactSrcDoc).toHaveBeenCalledWith(
        "module.exports.default = function Artifact() { return null; };",
        "Artifact.tsx",
        "<style>preview</style>",
      );
    });

    const iframe = await screen.findByTitle("Artifact.tsx preview");
    expect(container.querySelector("iframe")).toBe(iframe);
    expect(iframe.getAttribute("sandbox")).toBe("allow-scripts");
    expect(iframe.hasAttribute("srcdoc")).toBe(false);
    expect(iframe.getAttribute("src")).toMatch(/^blob:/);
    expect(iframe.getAttribute("referrerpolicy")).toBe("no-referrer");
    expect(await frames.readFrame(iframe)).toBe(
      `<html><head><meta name="referrer" content="no-referrer"><base href="${window.location.origin}/"></head><body>preview</body></html>`,
    );
  });

  it("shows a readable error when transpilation fails", async () => {
    vi.mocked(transpileReactArtifactSource).mockRejectedValue(
      new Error("Transpile exploded"),
    );

    render(
      <ArtifactReactPreview
        source="export default function Artifact() {"
        title="Broken.tsx"
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Failed to render React preview")).toBeTruthy();
    });

    expect(screen.getByText("Transpile exploded")).toBeTruthy();
  });
});

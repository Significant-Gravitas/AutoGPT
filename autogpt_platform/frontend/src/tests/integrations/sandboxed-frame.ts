import { vi } from "vitest";

// Captures the documents that SandboxedHtmlFrame hands to its iframe as blob
// URLs, so a test can read what the sandboxed page would load.
export function captureFrameDocuments() {
  const documents = new Map<string, Blob>();
  let count = 0;

  const createObjectURL = vi
    .spyOn(URL, "createObjectURL")
    .mockImplementation((object: Blob | MediaSource) => {
      count += 1;
      const url = `blob:http://localhost/frame-${count}`;
      if (object instanceof Blob) documents.set(url, object);
      return url;
    });
  const revokeObjectURL = vi
    .spyOn(URL, "revokeObjectURL")
    .mockImplementation(() => undefined);

  async function readFrame(iframe: Element | null | undefined) {
    const src = iframe?.getAttribute("src");
    const blob = src ? documents.get(src) : undefined;
    if (!blob) throw new Error(`No captured frame document for ${src}`);
    return blob.text();
  }

  return { createObjectURL, revokeObjectURL, readFrame };
}

import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ArtifactRef } from "../../../../store";
import type { ArtifactClassification } from "../../helpers";
import { decodeArtifactText } from "../decodeArtifactText";
import { clearContentCache, useArtifactContent } from "../useArtifactContent";

function fromHex(hex: string): ArrayBuffer {
  const pairs = hex.match(/../g) ?? [];
  return new Uint8Array(pairs.map((pair) => parseInt(pair, 16))).buffer;
}

describe("decodeArtifactText", () => {
  it("returns empty string for empty buffer", () => {
    expect(decodeArtifactText(new ArrayBuffer(0))).toBe("");
  });

  it("decodes UTF-8 and strips UTF-8 BOM", () => {
    const plain = new TextEncoder().encode("Zoë Ngata,€21.50").buffer;
    expect(decodeArtifactText(plain)).toBe("Zoë Ngata,€21.50");

    const encoded = new TextEncoder().encode("Employee,Note\r\nZoë,Café\r\n");
    const bom = new Uint8Array([0xef, 0xbb, 0xbf, ...encoded]).buffer;
    expect(decodeArtifactText(bom)).toBe("Employee,Note\r\nZoë,Café\r\n");

    const truncatedBom = fromHex("efbbbf436166c3a920e282");
    expect(decodeArtifactText(truncatedBom)).toBe("Café \ufffd");
  });

  it("falls back to Windows-1252 when bytes are not valid UTF-8", () => {
    // "Zoë Ngata,8,€21.50,Café break,José,O’Brien" in Windows-1252:
    // ë = 0xeb, € = 0x80, é = 0xe9, ’ = 0x92
    const buffer = fromHex(
      "5a6feb204e676174612c382c8032312e35302c436166e920" +
        "627265616b2c4a6f73e92c4f92427269656e",
    );
    const decoded = decodeArtifactText(buffer);
    expect(decoded).toBe("Zoë Ngata,8,€21.50,Café break,José,O’Brien");
    expect(decoded).not.toContain("\ufffd");
  });

  it("decodes UTF-16LE with BOM", () => {
    const text = "Shift swap: Zoë ⇄ José\r\n";
    const bytes = [0xff, 0xfe];
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i);
      bytes.push(code & 0xff, (code >> 8) & 0xff);
    }
    const decoded = decodeArtifactText(new Uint8Array(bytes).buffer);
    expect(decoded).toBe(text);
    expect(decoded).not.toContain("\ufffd");
  });

  it("decodes UTF-16BE with BOM", () => {
    const text = "Zoë ⇄ José";
    const bytes = [0xfe, 0xff];
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i);
      bytes.push((code >> 8) & 0xff, code & 0xff);
    }
    const decoded = decodeArtifactText(new Uint8Array(bytes).buffer);
    expect(decoded).toBe(text);
    expect(decoded).not.toContain("\ufffd");
  });
});

describe("useArtifactContent", () => {
  afterEach(() => {
    clearContentCache();
    vi.unstubAllGlobals();
  });

  it("previews a Windows-1252 CSV with its accents, not U+FFFD", async () => {
    // "Zoë,€21.50" in Windows-1252
    const body = fromHex("5a6feb2c8032312e3530");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));
    const artifact = {
      id: "cp1252-csv",
      title: "export.csv",
      mimeType: "text/csv",
      sourceUrl: "/api/proxy/api/internal/workspace/files/cp1252-csv/download",
      origin: "agent",
    } as ArtifactRef;
    const classification = { type: "csv" } as ArtifactClassification;

    const { result } = renderHook(() =>
      useArtifactContent(artifact, classification),
    );

    await waitFor(() => expect(result.current.content).toBe("Zoë,€21.50"));
  });
});

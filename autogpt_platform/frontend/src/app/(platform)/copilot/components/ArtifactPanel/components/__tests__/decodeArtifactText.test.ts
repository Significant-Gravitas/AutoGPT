import { describe, expect, it } from "vitest";
import { decodeArtifactText } from "../decodeArtifactText";

function toArrayBuffer(bytes: number[]): ArrayBuffer {
  return new Uint8Array(bytes).buffer;
}

describe("decodeArtifactText", () => {
  it("returns empty string for empty buffer", () => {
    expect(decodeArtifactText(new ArrayBuffer(0))).toBe("");
  });

  it("decodes UTF-8 and strips UTF-8 BOM", () => {
    const plain = new TextEncoder().encode("Zoë Ngata,€21.50").buffer;
    expect(decodeArtifactText(plain)).toBe("Zoë Ngata,€21.50");

    const bom = toArrayBuffer([
      0xef, 0xbb, 0xbf,
      ...new TextEncoder().encode("Employee,Note\r\nZoë,Café\r\n"),
    ]);
    expect(decodeArtifactText(bom)).toBe("Employee,Note\r\nZoë,Café\r\n");
  });

  it("falls back to Windows-1252 when bytes are not valid UTF-8", () => {
    // "Zoë Ngata,8,€21.50,Café break,José,O’Brien" in Windows-1252:
    // ë = 0xeb, € = 0x80, é = 0xe9, ’ = 0x92
    const bytes = [
      0x5a, 0x6f, 0xeb, 0x20, 0x4e, 0x67, 0x61, 0x74, 0x61, 0x2c, 0x38, 0x2c,
      0x80, 0x32, 0x31, 0x2e, 0x35, 0x30, 0x2c, 0x43, 0x61, 0x66, 0xe9, 0x20,
      0x62, 0x72, 0x65, 0x61, 0x6b, 0x2c, 0x4a, 0x6f, 0x73, 0xe9, 0x2c, 0x4f,
      0x92, 0x42, 0x72, 0x69, 0x65, 0x6e,
    ];
    const decoded = decodeArtifactText(toArrayBuffer(bytes));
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
    const decoded = decodeArtifactText(toArrayBuffer(bytes));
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
    const decoded = decodeArtifactText(toArrayBuffer(bytes));
    expect(decoded).toBe(text);
    expect(decoded).not.toContain("\ufffd");
  });
});

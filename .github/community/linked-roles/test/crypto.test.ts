import { describe, expect, it } from "vitest";
import {
  base64ToBytes,
  base64UrlToBytes,
  pkcs1ToPkcs8,
  seal,
  signRs256,
  unseal,
  verifyGitHubSignature,
} from "../src/crypto";
import { appKeyPair, randomKey, toPem } from "./helpers";

// Reads one DER element's header: returns where its content starts and how
// long it is.
function derElement(bytes: Uint8Array, offset: number): { start: number; length: number } {
  const first = bytes[offset + 1] ?? 0;
  if (first < 0x80) return { start: offset + 2, length: first };
  const lengthBytes = first & 0x7f;
  let length = 0;
  for (let i = 0; i < lengthBytes; i++) length = (length << 8) | (bytes[offset + 2 + i] ?? 0);
  return { start: offset + 2 + lengthBytes, length };
}

// PKCS#8 for RSA is SEQUENCE { version, algorithm, OCTET STRING { PKCS#1 } }.
function pkcs8ToPkcs1(pkcs8: Uint8Array): Uint8Array {
  const outer = derElement(pkcs8, 0);
  const version = derElement(pkcs8, outer.start);
  const algorithmOffset = version.start + version.length;
  const algorithm = derElement(pkcs8, algorithmOffset);
  const octet = derElement(pkcs8, algorithm.start + algorithm.length);
  return pkcs8.slice(octet.start, octet.start + octet.length);
}

describe("seal", () => {
  it("opens what it sealed, for the same purpose only", async () => {
    const key = randomKey();
    const sealed = await seal(key, "session-v1", "hello");
    expect(await unseal(key, "session-v1", sealed)).toBe("hello");
    expect(await unseal(key, "app-token-v1", sealed)).toBeNull();
    expect(await unseal(randomKey(), "session-v1", sealed)).toBeNull();
  });

  it("refuses a value that was changed", async () => {
    const key = randomKey();
    const sealed = await seal(key, "session-v1", "hello");
    const flipped = `${sealed.slice(0, -2)}${sealed.endsWith("AA") ? "BB" : "AA"}`;
    expect(await unseal(key, "session-v1", flipped)).toBeNull();
    expect(await unseal(key, "session-v1", "not base64 !")).toBeNull();
  });

  it("refuses a key that isn't 32 bytes", async () => {
    await expect(seal(btoa("short"), "session-v1", "hello")).rejects.toThrow(/32 random bytes/);
  });
});

describe("GitHub App keys", () => {
  it("signs with the PKCS#1 key GitHub hands out", async () => {
    const { privateKey, publicKey } = await appKeyPair();
    const pkcs8 = new Uint8Array((await crypto.subtle.exportKey("pkcs8", privateKey)) as ArrayBuffer);
    const pkcs1 = pkcs8ToPkcs1(pkcs8);
    expect(pkcs1ToPkcs8(pkcs1)).toEqual(pkcs8);

    // GitHub's download has real newlines; a secret pasted on one line has "\n".
    const githubPem = toPem("RSA PRIVATE KEY", pkcs1);
    for (const pem of [githubPem, githubPem.replace(/\n/g, "\\n")]) {
      const signature = await signRs256(pem, "payload");
      const valid = await crypto.subtle.verify(
        "RSASSA-PKCS1-v1_5",
        publicKey,
        base64UrlToBytes(signature),
        new TextEncoder().encode("payload"),
      );
      expect(valid).toBe(true);
    }
  });

  it("rejects something that isn't a private key", async () => {
    await expect(signRs256("not a key", "payload")).rejects.toThrow(/not a PEM private key/);
  });
});

describe("verifyGitHubSignature", () => {
  async function signature(secret: string, body: string): Promise<string> {
    const key = await crypto.subtle.importKey(
      "raw",
      new TextEncoder().encode(secret),
      { name: "HMAC", hash: "SHA-256" },
      false,
      ["sign"],
    );
    const mac = new Uint8Array(await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(body)));
    return `sha256=${[...mac].map((byte) => byte.toString(16).padStart(2, "0")).join("")}`;
  }

  it("accepts the right signature and nothing else", async () => {
    const body = new TextEncoder().encode('{"action":"opened"}').buffer as ArrayBuffer;
    const good = await signature("webhook-secret", '{"action":"opened"}');
    expect(await verifyGitHubSignature("webhook-secret", body, good)).toBe(true);
    expect(await verifyGitHubSignature("webhook-secret", body, await signature("other", '{"action":"opened"}'))).toBe(
      false,
    );
    expect(await verifyGitHubSignature("webhook-secret", body, null)).toBe(false);
    expect(await verifyGitHubSignature("webhook-secret", body, "sha1=abc")).toBe(false);
    expect(await verifyGitHubSignature("", body, good)).toBe(false);
  });
});

describe("base64", () => {
  it("decodes standard base64", () => {
    expect([...base64ToBytes("AQID")]).toEqual([1, 2, 3]);
  });
});

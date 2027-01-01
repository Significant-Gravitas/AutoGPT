import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { describe, expect, it } from "vitest";
import { replyJson } from "../src/reply";

// Devvit throws away a nonempty reply that has no Content-Length
// (fetchWebbit in @devvit/build-pack), so every endpoint's answer needs one.

describe("replyJson", () => {
  it("sends JSON with a Content-Length in bytes", async () => {
    const body = { showToast: "Synced ✓" };
    const server = createServer((_request, response) => replyJson(response, 200, body));
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    try {
      const { port } = server.address() as AddressInfo;
      const response = await fetch(`http://127.0.0.1:${port}/`, { method: "POST" });
      const text = await response.text();
      expect(response.headers.get("content-length")).toBe(String(Buffer.byteLength(text)));
      expect(response.headers.get("content-type")).toBe("application/json");
      expect(JSON.parse(text)).toEqual(body);
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
  });
});

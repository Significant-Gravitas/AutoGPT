// @vitest-environment node
import { dirname, join, relative } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { isProtectedPage } from "@/lib/auth/helpers";

vi.mock("@/services/environment", () => ({
  environment: { getAGPTServerBaseUrl: vi.fn(() => "https://backend.test") },
}));

import { GET, dynamic } from "../route";

// Next hands a route its request. This one is written to take none of it.
const handler: (request: Request) => Promise<Response> = GET;

// Where Next serves this route: its folder under src/app.
const SERVED_AT = `/${relative(join(__dirname, "../../.."), dirname(__dirname))}`;

const BACKEND_DOCUMENT = "https://backend.test/api/mcp/oauth/client-metadata";

// What the backend writes for production.
const DOCUMENT = {
  client_id: "https://platform.agpt.co/oauth/client-metadata.json",
  client_name: "AutoGPT",
  client_uri: "https://agpt.co",
  logo_uri: "https://platform.agpt.co/apple-touch-icon.png",
  redirect_uris: ["https://platform.agpt.co/auth/integrations/mcp_callback"],
  grant_types: ["authorization_code", "refresh_token"],
  response_types: ["code"],
  token_endpoint_auth_method: "none",
  token_endpoint_auth_methods_supported: ["none"],
  application_type: "web",
};

const backend = vi.fn<typeof fetch>();

beforeEach(() => {
  backend.mockReset();
  vi.stubGlobal("fetch", backend);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("the client metadata document", () => {
  it("is served where the client ID points", () => {
    expect(SERVED_AT).toBe("/oauth/client-metadata.json");
    expect(new URL(DOCUMENT.client_id).pathname).toBe(SERVED_AT);
  });

  it("serves the backend's document as public JSON that servers may cache", async () => {
    backend.mockResolvedValue(Response.json(DOCUMENT));

    const response = await GET();

    expect(backend).toHaveBeenCalledWith(BACKEND_DOCUMENT, expect.anything());
    expect(response.status).toBe(200);
    expect(response.headers.get("Content-Type")).toMatch(/^application\/json/);
    expect(response.headers.get("Cache-Control")).toBe(
      "public, max-age=300, s-maxage=300",
    );
    expect(await response.json()).toEqual(DOCUMENT);
  });

  it("takes nothing from the request that fetches it", async () => {
    backend.mockResolvedValue(Response.json(DOCUMENT));

    await handler(
      new Request("https://attacker.example/oauth/client-metadata.json", {
        headers: { Host: "attacker.example", Cookie: "session=secret" },
      }),
    );

    const [url, init] = backend.mock.calls[0];
    expect(url).toBe(BACKEND_DOCUMENT);
    expect(init?.headers).toBeUndefined();
  });

  it("is not found where the backend has none, as on a plain-http deployment", async () => {
    backend.mockResolvedValue(new Response(null, { status: 404 }));

    const response = await GET();

    expect(response.status).toBe(404);
    expect(response.headers.get("Cache-Control")).toBe("no-store");
  });

  it.each([
    [
      "fails",
      () => backend.mockResolvedValue(new Response(null, { status: 500 })),
    ],
    [
      "can't be reached",
      () => backend.mockRejectedValue(new TypeError("fetch failed")),
    ],
    [
      "answers something else than JSON",
      () => backend.mockResolvedValue(new Response("<html>")),
    ],
  ])(
    "is unavailable, and not cached, while the backend %s",
    async (_, arrange) => {
      arrange();

      const response = await GET();

      expect(response.status).toBe(503);
      expect(response.headers.get("Cache-Control")).toBe("no-store");
    },
  );

  it("asks for no sign-in and is read when asked for", () => {
    expect(isProtectedPage(SERVED_AT)).toBe(false);
    expect(dynamic).toBe("force-dynamic");
  });
});

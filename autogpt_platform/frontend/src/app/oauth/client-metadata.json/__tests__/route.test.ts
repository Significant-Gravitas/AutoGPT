// @vitest-environment node
import { dirname, join, relative } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { isProtectedPage } from "@/lib/auth/helpers";
import { GET, dynamic } from "../route";

// Next hands a route its request. This one is written to take none of it.
const handler: (request: Request) => Response = GET;

// Where Next serves this route: its folder under src/app.
const SERVED_AT = `/${relative(join(__dirname, "../../.."), dirname(__dirname))}`;

async function documentFor(frontendURL: string) {
  vi.stubEnv("BETTER_AUTH_URL", frontendURL);
  return GET().json();
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "");
});

afterEach(() => {
  vi.unstubAllEnvs();
});

describe.each([
  ["production", "https://platform.agpt.co"],
  ["dev", "https://dev-builder.agpt.co"],
])("the %s document", (_, origin) => {
  it("names AutoGPT, its own address and that deployment's MCP callback", async () => {
    expect(await documentFor(origin)).toEqual({
      client_id: `${origin}/oauth/client-metadata.json`,
      client_name: "AutoGPT",
      client_uri: "https://agpt.co",
      logo_uri: `${origin}/apple-touch-icon.png`,
      redirect_uris: [`${origin}/auth/integrations/mcp_callback`],
      grant_types: ["authorization_code", "refresh_token"],
      response_types: ["code"],
      token_endpoint_auth_method: "none",
      token_endpoint_auth_methods_supported: ["none"],
      application_type: "web",
    });
  });
});

describe("the client metadata document", () => {
  it("has the client ID of the URL it is served at", async () => {
    const document = await documentFor("https://platform.agpt.co");

    expect(SERVED_AT).toBe("/oauth/client-metadata.json");
    expect(document.client_id).toBe(`https://platform.agpt.co${SERVED_AT}`);
  });

  it("writes the address as a browser does, so the backend's ID matches", async () => {
    const document = await documentFor("https://Platform.agpt.co:443/");

    expect(document.client_id).toBe(
      "https://platform.agpt.co/oauth/client-metadata.json",
    );
  });

  it("falls back to the frontend's public address", async () => {
    vi.stubEnv("BETTER_AUTH_URL", "");
    vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "https://autogpt.example.com");

    const document = await GET().json();

    expect(document.redirect_uris).toEqual([
      "https://autogpt.example.com/auth/integrations/mcp_callback",
    ]);
  });

  it("takes nothing from the request that fetches it", async () => {
    vi.stubEnv("BETTER_AUTH_URL", "https://platform.agpt.co");

    const response = handler(
      new Request("https://attacker.example/oauth/client-metadata.json", {
        headers: { Host: "attacker.example", "X-Forwarded-Host": "x.example" },
      }),
    );

    expect((await response.json()).client_id).toBe(
      "https://platform.agpt.co/oauth/client-metadata.json",
    );
  });

  it("is public JSON that servers may cache, with no sign-in asked for", async () => {
    vi.stubEnv("BETTER_AUTH_URL", "https://platform.agpt.co");

    const response = GET();

    expect(response.status).toBe(200);
    expect(response.headers.get("Content-Type")).toMatch(/^application\/json/);
    expect(response.headers.get("Cache-Control")).toBe("public, max-age=300");
    expect(isProtectedPage(SERVED_AT)).toBe(false);
    expect(dynamic).toBe("force-dynamic");
  });

  it("stays well under the 5 KB servers are told to read", async () => {
    vi.stubEnv("BETTER_AUTH_URL", "https://platform.agpt.co");

    const body = await GET().text();

    expect(new TextEncoder().encode(body).length).toBeLessThan(1024);
  });
});

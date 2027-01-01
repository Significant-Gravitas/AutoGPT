// @vitest-environment node
import { join } from "node:path";
import type { NextConfig } from "next";
import {
  unstable_doesMiddlewareMatch,
  unstable_getResponseFromNextConfig,
} from "next/experimental/testing/server";
import { NextRequest, NextResponse } from "next/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/lib/auth/middleware", () => ({
  authMiddleware: async () => NextResponse.next(),
}));

import { config, middleware } from "../middleware";

const POLICY = "Content-Security-Policy";

// The policy the config sends for a page, before the middleware's.
async function configuredPolicy(path: string) {
  const { default: nextConfig } = await vi.importActual<{
    default: NextConfig;
  }>(join(process.cwd(), "next.config.mjs"));
  const response = await unstable_getResponseFromNextConfig({
    url: `https://app.example.com${path}`,
    nextConfig,
  });
  return response.headers.get(POLICY);
}

async function sentPolicy(path: string) {
  const url = `https://app.example.com${path}`;
  const headers = { host: "app.example.com" };
  const response = await middleware(new NextRequest(url, { headers }));
  return response.headers.get(POLICY);
}

describe("the policy a page is sent", () => {
  it.each(["/share/token", "/share/chat/token", "/share/chat/token.png"])(
    "names the pictures a shared page may show, once: %s",
    async (path) => {
      expect(
        unstable_doesMiddlewareMatch({ config, nextConfig: {}, url: path }),
      ).toBe(true);
      expect(await configuredPolicy(path)).toBeNull();

      const policy = await sentPolicy(path);
      // What every other page is sent, and the pictures.
      const usual = await configuredPolicy("/");
      expect(policy?.startsWith(`${usual}; img-src `)).toBe(true);
      expect(policy).toContain(" app.example.com/api/proxy/api/public/shared/");
      expect(policy).toMatch(
        /media-src .+; style-src .+; font-src .+; object-src/,
      );
      expect(policy).not.toMatch(/(script|connect|default)-src/);
    },
  );

  it("sends it whatever the case of the path", async () => {
    expect(await sentPolicy("/Share/token")).toContain("img-src ");
  });

  it("leaves the page an HTML preview loads in to send its own", async () => {
    expect(await configuredPolicy("/api/shared-preview")).toBeNull();
    expect(await sentPolicy("/api/shared-preview")).toBeNull();
  });

  it.each(["/", "/copilot", "/sharepoint", "/library/share/a"])(
    "stays as it was on %s",
    async (path) => {
      expect(await configuredPolicy(path)).toBe("frame-ancestors 'self'");
      expect(await sentPolicy(path)).toBeNull();
    },
  );
});

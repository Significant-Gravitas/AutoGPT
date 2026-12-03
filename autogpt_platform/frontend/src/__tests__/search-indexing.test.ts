import { join } from "node:path";
import type { NextConfig } from "next";
import { unstable_getResponseFromNextConfig } from "next/experimental/testing/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import robots from "@/app/robots";

interface Deployment {
  name: string;
  appEnv: string;
  behaveAs: string;
  vercelEnv?: string;
  vercelTargetEnv?: string;
}

const PRODUCTION: Deployment[] = [
  {
    name: "production",
    appEnv: "prod",
    behaveAs: "CLOUD",
    vercelEnv: "production",
    vercelTargetEnv: "production",
  },
  {
    name: "production with APP_ENV=production",
    appEnv: "production",
    behaveAs: "CLOUD",
    vercelEnv: "production",
    vercelTargetEnv: "production",
  },
];

const NOT_PRODUCTION: Deployment[] = [
  {
    name: "a Vercel branch preview",
    appEnv: "prod",
    behaveAs: "CLOUD",
    vercelEnv: "preview",
    vercelTargetEnv: "preview",
  },
  {
    name: "a preview with no target env",
    appEnv: "prod",
    behaveAs: "CLOUD",
    vercelEnv: "preview",
  },
  {
    name: "the dev deployment (staging)",
    appEnv: "dev",
    behaveAs: "CLOUD",
    vercelEnv: "preview",
    vercelTargetEnv: "staging",
  },
  {
    name: "local dev and self-hosted builds",
    appEnv: "local",
    behaveAs: "LOCAL",
  },
];

const PATHS = [
  "/",
  "/marketplace/agent/exaai/news-aummarizer-with-exa-ai",
  "/api/proxy/api/internal/store/agents",
];

// next.config.mjs reads Vercel's own variables at build time; the app reads
// the NEXT_PUBLIC_ copies it mirrors them into.
function stubDeployment(deployment: Deployment) {
  vi.stubEnv("NEXT_PUBLIC_APP_ENV", deployment.appEnv);
  vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", deployment.behaveAs);
  vi.stubEnv("VERCEL_ENV", deployment.vercelEnv);
  vi.stubEnv("VERCEL_TARGET_ENV", deployment.vercelTargetEnv);
  vi.stubEnv("NEXT_PUBLIC_VERCEL_ENV", deployment.vercelEnv ?? "");
  vi.stubEnv("NEXT_PUBLIC_VERCEL_TARGET_ENV", deployment.vercelTargetEnv ?? "");
}

async function xRobotsTags(paths: string[]) {
  vi.resetModules();
  const { default: nextConfig } = await vi.importActual<{
    default: NextConfig;
  }>(join(process.cwd(), "next.config.mjs"));
  return Promise.all(
    paths.map(async (path) => {
      const response = await unstable_getResponseFromNextConfig({
        url: `http://localhost:3000${path}`,
        nextConfig,
      });
      return response.headers.get("x-robots-tag");
    }),
  );
}

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("search indexing", () => {
  it.each(PRODUCTION)("lets search engines index $name", async (deployment) => {
    stubDeployment(deployment);
    vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "https://platform.agpt.co");

    expect(robots().rules).toMatchObject({
      userAgent: "*",
      allow: expect.arrayContaining(["/"]),
    });
    expect(robots().sitemap).toBe("https://platform.agpt.co/sitemap.xml");
    expect(await xRobotsTags(PATHS)).toEqual([null, null, null]);
  });

  it.each(NOT_PRODUCTION)(
    "keeps $name out of search results",
    async (deployment) => {
      stubDeployment(deployment);

      expect(robots().rules).toMatchObject({
        userAgent: "*",
        allow: expect.arrayContaining(["/"]),
      });
      expect(await xRobotsTags(PATHS)).toEqual([
        "noindex",
        "noindex",
        "noindex",
      ]);
    },
  );
});

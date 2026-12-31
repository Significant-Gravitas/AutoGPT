import { join } from "node:path";
import type { NextConfig } from "next";
import { getPathMatch } from "next/dist/shared/lib/router/utils/path-match";
import {
  compileNonPath,
  prepareDestination,
} from "next/dist/shared/lib/router/utils/prepare-destination";
import { describe, expect, it, vi } from "vitest";

async function follow(path: string) {
  const { default: nextConfig } = await vi.importActual<{
    default: NextConfig;
  }>(join(process.cwd(), "next.config.mjs"));
  const url = new URL(path, "https://platform.agpt.co");
  for (const { source, destination } of (await nextConfig.redirects?.()) ??
    []) {
    const params = getPathMatch(source, { strict: true })(url.pathname);
    if (!params) continue;
    const { parsedDestination } = prepareDestination({
      appendParamsToQuery: false,
      destination,
      params,
      query: Object.fromEntries(url.searchParams),
    });
    const query = new URLSearchParams(
      parsedDestination.query as Record<string, string>,
    ).toString();
    const pathname = compileNonPath(parsedDestination.pathname ?? "", params);
    return query ? `${pathname}?${query}` : pathname;
  }
  return null;
}

describe("next.config.mjs redirects", () => {
  it.each([
    ["/team", "/experts"],
    ["/team/3f8b0f7e", "/experts/3f8b0f7e"],
    ["/team/autopilot?tab=workflows", "/experts/autopilot?tab=workflows"],
  ])("sends the old address %s to %s", async (from, to) => {
    expect(await follow(from)).toBe(to);
  });

  it.each(["/teams", "/teams/team-design", "/experts", "/marketplace"])(
    "leaves %s alone",
    async (path) => {
      expect(await follow(path)).toBeNull();
    },
  );
});

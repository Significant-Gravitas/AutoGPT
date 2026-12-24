// @vitest-environment node
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { NextConfig } from "next";
import {
  getRedirectUrl,
  isRewrite,
  unstable_doesMiddlewareMatch,
  unstable_getResponseFromNextConfig,
} from "next/experimental/testing/server";
import { NextRequest } from "next/server";
import { describe, expect, it, vi } from "vitest";
import { GET } from "../app/install.sh/route";
import { config, middleware } from "../middleware";

async function nextConfig() {
  const { default: loaded } = await vi.importActual<{ default: NextConfig }>(
    join(process.cwd(), "next.config.mjs"),
  );
  return loaded;
}

// The Local PC setup card's commands fetch these with curl and PowerShell,
// from a computer that has no session with this deployment.
describe("the Local PC install scripts", () => {
  it.each(["/local-pc/install.sh", "/local-pc/install.ps1"])(
    "%s is served to a visitor who is not signed in",
    async (path) => {
      expect(existsSync(join(process.cwd(), "public", path))).toBe(true);

      const response = await middleware(
        new NextRequest(`https://platform.example.com${path}`),
      );

      expect(response.headers.get("location")).toBeNull();
      expect(response.headers.get("x-middleware-next")).toBe("1");
    },
  );

  // The one command for a Mac or a Linux computer is
  // `curl -fsSL <address>/install.sh | sh`: the script at the site's root,
  // which the deployment writes with its own two addresses in it.
  it("/install.sh is given to a visitor who is not signed in, with no redirect", async () => {
    const url = "https://platform.example.com/install.sh";

    // The sign-in middleware sees the request, and lets it through.
    expect(unstable_doesMiddlewareMatch({ config, url: "/install.sh" })).toBe(
      true,
    );
    const through = await middleware(new NextRequest(url));
    expect(through.status).toBe(200);
    expect(through.headers.get("location")).toBeNull();
    expect(through.headers.get("x-middleware-next")).toBe("1");

    // Next's settings send it nowhere else: no redirect, which the command
    // over plain HTTP would not follow, and no rewrite to the installer
    // under /local-pc/, which connects a computer to no AutoGPT by itself.
    const response = await unstable_getResponseFromNextConfig({
      url,
      nextConfig: await nextConfig(),
    });
    expect(getRedirectUrl(response)).toBeNull();
    expect(isRewrite(response)).toBe(false);
    // No file answers in the route's place either: one in public/ would.
    expect(existsSync(join(process.cwd(), "public", "install.sh"))).toBe(false);

    // The route answers: a script, as text a shell reads, that names this
    // deployment's installer.
    const answer = GET();
    expect(answer.status).toBe(200);
    expect(answer.headers.get("location")).toBeNull();
    const script = await answer.text();
    expect(script.startsWith("#!/bin/sh\n")).toBe(true);
    expect(script).toContain("/local-pc/install.sh'\n");
  });

  it("the installer under /local-pc/ is the file, and no other path at the root is the command", async () => {
    const installer = readFileSync(
      join(process.cwd(), "public", "local-pc", "install.sh"),
      "utf8",
    );
    expect(installer.startsWith("#!/bin/sh\n")).toBe(true);

    for (const path of [
      "/local-pc/install.sh",
      "/install.ps1",
      "/install.sh/more",
      "/install",
    ]) {
      const response = await unstable_getResponseFromNextConfig({
        url: `https://platform.example.com${path}`,
        nextConfig: await nextConfig(),
      });

      expect(isRewrite(response)).toBe(false);
      expect(getRedirectUrl(response)).toBeNull();
    }
  });
});

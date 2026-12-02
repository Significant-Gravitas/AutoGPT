// @vitest-environment node
import { existsSync } from "node:fs";
import { join } from "node:path";
import { NextRequest } from "next/server";
import { describe, expect, it } from "vitest";
import { middleware } from "../middleware";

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
});

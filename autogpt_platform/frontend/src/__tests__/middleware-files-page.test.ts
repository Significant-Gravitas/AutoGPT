// @vitest-environment node
import { unstable_doesMiddlewareMatch } from "next/experimental/testing/server";
import { NextRequest } from "next/server";
import { describe, expect, it } from "vitest";
import { sessionTokenCookieName } from "../lib/auth/base-url";
import { config, middleware } from "../middleware";

// AutoGPT's MCP server links an app's files to the Files page (FILES_PAGE in
// backend/backend/copilot/tools/external_links.py), so these links are opened
// by people who may not be signed in to AutoGPT in that browser.
const FILES_LINK = "https://platform.example.com/artifacts?folder=reports";

describe("a Files page link", () => {
  it("sends a visitor who is not signed in to log in, then back to the link", async () => {
    expect(unstable_doesMiddlewareMatch({ config, url: "/artifacts" })).toBe(
      true,
    );

    const response = await middleware(new NextRequest(FILES_LINK));

    const location = response.headers.get("location");
    expect(location).not.toBeNull();
    const login = new URL(location ?? "", FILES_LINK);
    expect(login.pathname).toBe("/login");
    expect(login.searchParams.get("next")).toBe("/artifacts?folder=reports");
  });

  it("opens the page for a visitor who is signed in", async () => {
    const response = await middleware(
      new NextRequest(FILES_LINK, {
        headers: { cookie: `${sessionTokenCookieName(true)}=a-session` },
      }),
    );

    expect(response.headers.get("location")).toBeNull();
    expect(response.headers.get("x-middleware-next")).toBe("1");
  });
});

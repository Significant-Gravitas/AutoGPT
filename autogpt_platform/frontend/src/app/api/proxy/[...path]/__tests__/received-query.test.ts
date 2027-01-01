// @vitest-environment node
// Node's own Request and Next's NextRequest, as the proxy route gets them.
import { describe, expect, it } from "vitest";
import { NextRequest } from "next/server";
import { getReceivedQueryString } from "../route.helpers";

describe("getReceivedQueryString", () => {
  it.each([
    "?redirect_uri=http%3A%2F%2F127.0.0.1%3A18766%2Foauth%2Fcallback%2Fabc",
    "?redirect_uri=http://[::1]:18766/oauth/callback",
  ])("keeps a loopback redirect_uri as it was sent: %s", (query) => {
    const req = new NextRequest(`https://app.test/api/proxy/api/x${query}`);

    expect(getReceivedQueryString(req)).toBe(query);
  });

  it("reads the query of a plain Request", () => {
    const req = new Request("https://app.test/api/proxy/api/x?page=2");

    expect(getReceivedQueryString(req)).toBe("?page=2");
  });

  it("returns an empty string when there is no query", () => {
    const req = new NextRequest("https://app.test/api/proxy/api/x");

    expect(getReceivedQueryString(req)).toBe("");
  });

  it("falls back to req.url for an object that isn't a real Request", () => {
    const notARequest = Object.create(Request.prototype, {
      url: { value: "https://app.test/api/proxy/api/x?page=3" },
    }) as Request;

    expect(getReceivedQueryString(notARequest)).toBe("?page=3");
  });
});

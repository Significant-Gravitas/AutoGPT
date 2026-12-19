import { describe, expect, it } from "vitest";

import { getOAuthServerRule, normalizeZendeskServer } from "../helpers";

// The same cases as backend/blocks/zendesk/_account_test.py, whose rule
// checks the address again.
describe("normalizeZendeskServer", () => {
  it.each([
    "acme",
    "ACME",
    "  acme\n",
    "acme.zendesk.com",
    "Acme.Zendesk.com",
    "acme.zendesk.com/",
    "acme.zendesk.com:443",
    "https://acme.zendesk.com",
    "HTTPS://ACME.ZENDESK.COM/",
    "https://acme.zendesk.com/agent/tickets/35436?x=1#top",
    "https://acme.zendesk.com:443/",
  ])("names the account from %j", (typed) => {
    expect(normalizeZendeskServer(typed)).toEqual({ host: "acme.zendesk.com" });
  });

  it.each([
    "",
    "   ",
    "http://acme.zendesk.com",
    "smtp://acme.zendesk.com",
    "evil.com",
    "https://evil.com/acme.zendesk.com",
    "https://evil.com?x=.zendesk.com",
    "https://evil.com#.zendesk.com",
    "acme.zendesk.com.evil.com",
    "acme.zendesk.co",
    "zendesk.com",
    ".zendesk.com",
    "a.b.zendesk.com",
    "acme.zendesk.com.",
    "-acme",
    "acme-",
    "ac_me",
    "acme.zendesk.com:8443",
    "acme.zendesk.com:99999",
    "https://acme.zendesk.com@evil.com",
    "https://user:pass@acme.zendesk.com",
    "evil.com\\@acme.zendesk.com",
    "evil.com\\.zendesk.com",
    "\u0430cme",
    "127.0.0.1",
    "[::1]",
  ])("refuses %j with what to enter", (typed) => {
    expect(normalizeZendeskServer(typed)).toEqual({
      error:
        "Enter your Zendesk account's address, like yourcompany.zendesk.com, or just yourcompany.",
    });
  });

  it.each(["www", "support", "developer", "status", "api"])(
    "refuses Zendesk's own %s site",
    (label) => {
      const check = normalizeZendeskServer(`https://${label}.zendesk.com/`);
      expect(check).toEqual({
        error: expect.stringContaining("is Zendesk's own site, not an account"),
      });
    },
  );
});

describe("getOAuthServerRule", () => {
  it("asks Zendesk for the account and no other provider for anything", () => {
    expect(getOAuthServerRule("zendesk")?.label).toBe("Zendesk address");
    expect(getOAuthServerRule("github")).toBeNull();
  });
});

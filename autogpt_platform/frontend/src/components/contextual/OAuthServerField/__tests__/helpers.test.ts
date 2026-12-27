import { describe, expect, it } from "vitest";

import {
  getOAuthServerRule,
  normalizeCloverServer,
  normalizeZendeskServer,
} from "../helpers";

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

  // URL() reads a bare 12345 or 0x1f as an IPv4 address; the backend reads
  // it as the account's first part, so this must too.
  it.each(["12345", "0x1f", "1-2"])(
    "names the account %j whose first part looks like a number",
    (label) => {
      const host = `${label}.zendesk.com`;
      expect(normalizeZendeskServer(label)).toEqual({ host });
      expect(normalizeZendeskServer(host)).toEqual({ host });
    },
  );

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
  it("asks only the providers with a server per account or region", () => {
    expect(getOAuthServerRule("zendesk")?.label).toBe("Zendesk address");
    expect(getOAuthServerRule("clover")?.check("")).toEqual({
      host: "www.clover.com",
    });
    expect(getOAuthServerRule("github")).toBeNull();
  });
});

// The same cases as backend/blocks/clover/_api_test.py, whose rule checks the
// address again.
describe("normalizeCloverServer", () => {
  it.each([
    ["", "www.clover.com"],
    ["  clover.com ", "www.clover.com"],
    ["https://www.clover.com/dashboard/m/ABC", "www.clover.com"],
    ["www.eu.clover.com", "www.eu.clover.com"],
    ["https://eu.clover.com/home", "www.eu.clover.com"],
    ["LA.clover.com", "www.la.clover.com"],
    ["https://sandbox.dev.clover.com/dashboard", "sandbox.dev.clover.com"],
  ])("reads %j as %s", (typed, host) => {
    expect(normalizeCloverServer(typed)).toEqual({ host });
  });

  it.each([
    "example.com",
    "www.clover.com.example.com",
    "https://www.clover.com@example.com",
    "evil.clover.com",
    "http://[",
  ])("refuses %j", (typed) => {
    expect(normalizeCloverServer(typed)).toHaveProperty("error");
  });
});

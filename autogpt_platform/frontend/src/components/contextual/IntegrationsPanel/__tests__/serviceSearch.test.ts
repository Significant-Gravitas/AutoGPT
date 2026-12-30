import { describe, expect, test } from "vitest";

import {
  matchesSearchDescription,
  matchesSearchTerms,
  serviceSearchAliases,
} from "../serviceSearch";

describe("serviceSearchAliases", () => {
  test("normalizes mcp_ prefixes and legacy microsoft_365_copilot", () => {
    expect(serviceSearchAliases("mcp_highlevel")).toContain("gohighlevel");
    expect(serviceSearchAliases("microsoft_365_copilot")).toContain("outlook");
  });

  test("ignores Object.prototype keys", () => {
    expect(serviceSearchAliases("constructor")).toEqual([]);
    expect(serviceSearchAliases("toString")).toEqual([]);
  });
});

describe("matchesSearchTerms", () => {
  test("matches across separators without letting separator-only queries match everything", () => {
    expect(matchesSearchTerms(["SAM.gov", "sam_gov"], "samgov")).toBe(true);
    expect(matchesSearchTerms(["SAM.gov", "sam_gov"], "sam gov")).toBe(true);
    expect(matchesSearchTerms(["SAM.gov", "sam_gov"], ".")).toBe(true);
    expect(matchesSearchTerms(["GitHub", "github"], ".")).toBe(false);
    expect(matchesSearchTerms(["GitHub", "github"], "-")).toBe(false);
  });
});

describe("matchesSearchDescription", () => {
  test("matches prose case-insensitively without crossing word boundaries", () => {
    expect(
      matchesSearchDescription("Outlook mail, calendar, files", "outlook mail"),
    ).toBe(true);
    expect(matchesSearchDescription("Contact our team", "to")).toBe(false);
  });
});

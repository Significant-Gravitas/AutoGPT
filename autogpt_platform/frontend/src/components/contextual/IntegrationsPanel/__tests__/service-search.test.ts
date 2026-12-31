import { describe, expect, test } from "vitest";

import {
  matchesSearchDescription,
  matchesSearchTerms,
  serviceSearchAliases,
} from "../service-search";

describe("serviceSearchAliases", () => {
  test("looks a service's other names up by its service id", () => {
    expect(serviceSearchAliases("highlevel")).toContain("leadconnector");
    expect(serviceSearchAliases("microsoft")).toContain("outlook");
    expect(serviceSearchAliases("github")).toEqual([]);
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

import { describe, expect, it } from "vitest";

import { newOrganizationSchema, slugsFor } from "../helpers";

describe("the first address tried for a name", () => {
  it.each([
    ["has dashes between its words", "Acme Inc.", "acme-inc"],
    ["has none around them", "  ~Acme~  ", "acme"],
    [
      "ends with no dash where it is cut",
      `${"a".repeat(49)} tail`,
      "a".repeat(49),
    ],
  ])("%s", (_, name, slug) => {
    expect(slugsFor(name).next().value).toBe(slug);
  });
});

describe("what the company does", () => {
  it.each([
    [2000, "x", true],
    [2001, "x", false],
    // One character each to the server, and two in a string's length.
    [2000, "🍞", true],
    [2001, "🍞", false],
  ])("may have %i of %s: %s", (length, character, fits) => {
    const about = character.repeat(length);
    expect(
      newOrganizationSchema.safeParse({ name: "Acme", about }).success,
    ).toBe(fits);
  });
});

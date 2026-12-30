import { describe, expect, it } from "vitest";

import { createOrgSchema, slugForRequiredName, slugify } from "../schema";

describe("slugify", () => {
  it("lowercases and dash-separates a name", () => {
    expect(slugify("Acme Inc.")).toBe("acme-inc");
  });

  it("strips leading and trailing separators", () => {
    expect(slugify("  ~Acme~  ")).toBe("acme");
  });

  it("never produces a trailing dash after truncating a long name", () => {
    // The separator lands on the 50th character, so a naive slice leaves a
    // trailing dash and the generated slug fails schema validation.
    const slug = slugify(`${"a".repeat(49)} tail`);

    expect(slug).toBe("a".repeat(49));
    expect(slug.endsWith("-")).toBe(false);
    expect(
      createOrgSchema.safeParse({ name: "long org", slug, description: "" })
        .success,
    ).toBe(true);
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
    const description = character.repeat(length);
    expect(
      createOrgSchema.safeParse({ name: "Acme", slug: "acme", description })
        .success,
    ).toBe(fits);
  });
});

describe("slugForRequiredName", () => {
  it.each(["東京商事", "AB", "???"])(
    "gives %s a slug the form accepts",
    (name) => {
      const slug = slugForRequiredName(name);
      expect(slug).toMatch(/^team-/);
      expect(createOrgSchema.safeParse({ name, slug }).success).toBe(true);
    },
  );

  it("keeps a name's own slug, and leaves the form empty without a name", () => {
    expect(slugForRequiredName("Acme Inc")).toBe("acme-inc");
    expect(slugForRequiredName("")).toBe("");
  });
});

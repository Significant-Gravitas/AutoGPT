import { describe, expect, it } from "vitest";
import { getBioLead } from "../helpers";

describe("getBioLead", () => {
  it("keeps the first two whole sentences", () => {
    expect(getBioLead("Hi there. I build things! Really? Yes.")).toBe(
      "Hi there. I build things!",
    );
  });

  it("returns a bio without sentence breaks unchanged", () => {
    expect(getBioLead("  Just one line  ")).toBe("Just one line");
  });
});

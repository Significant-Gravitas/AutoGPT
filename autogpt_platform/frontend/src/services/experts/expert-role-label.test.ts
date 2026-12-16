import { describe, expect, test } from "vitest";
import { getExpertRoleLabel, getExpertTitle } from "./expert-role-label";

describe("getExpertRoleLabel", () => {
  test("shortens long roster roles", () => {
    expect(getExpertRoleLabel("Social & Content Repurposing")).toBe(
      "Social Media Manager",
    );
    expect(getExpertRoleLabel("Market & Competitor Intelligence")).toBe(
      "Market Research Analyst",
    );
  });

  test("keeps other roles unchanged", () => {
    expect(getExpertRoleLabel("My custom role")).toBe("My custom role");
  });

  test("keeps roles named like built-in object keys unchanged", () => {
    for (const role of ["constructor", "__proto__", "toString"]) {
      expect(getExpertRoleLabel(role)).toBe(role);
    }
  });
});

describe("getExpertTitle", () => {
  test("prefers the job title", () => {
    expect(getExpertTitle("Lead Market Analyst", "Sales")).toBe(
      "Lead Market Analyst",
    );
  });

  test("falls back to the role's title, then nothing", () => {
    expect(getExpertTitle(null, "Sales")).toBe("Sales Development Rep");
    expect(getExpertTitle("  ", "My custom role")).toBe("My custom role");
    expect(getExpertTitle(undefined, "")).toBeNull();
    expect(getExpertTitle(null, null)).toBeNull();
  });
});

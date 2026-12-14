import { ExpertAvatarRequestCategory } from "@/app/api/__generated__/models/expertAvatarRequestCategory";
import { describe, expect, test } from "vitest";
import {
  CATEGORY_OPTIONS,
  categoryForRole,
  colorForCategory,
  isCategory,
  jobTitleExampleFor,
  nameExampleFor,
  roleFor,
} from "./categories";

describe("category helpers", () => {
  test("maps a prefill link's role ids onto their area", () => {
    expect(categoryForRole("marketer")).toBe("marketing");
    expect(categoryForRole("developer")).toBe("development");
    expect(categoryForRole("analyst")).toBe("finance");
    expect(categoryForRole("recruiter")).toBe("operations");
  });

  test("returns null for a role outside those ids", () => {
    expect(categoryForRole("Chief of staff")).toBeNull();
    expect(categoryForRole(null)).toBeNull();
  });

  test.each(Object.values(ExpertAvatarRequestCategory))(
    "gives %s a role, a color and examples",
    (category) => {
      expect(roleFor(category)).toBeTruthy();
      expect(colorForCategory(category)).toBeTruthy();
      expect(nameExampleFor(category)).toBeTruthy();
      expect(jobTitleExampleFor(category)).toBeTruthy();
    },
  );

  test("offers every area once, General first", () => {
    expect(CATEGORY_OPTIONS[0]).toEqual({ value: "general", label: "General" });
    expect(CATEGORY_OPTIONS.map((option) => option.value).sort()).toEqual(
      Object.values(ExpertAvatarRequestCategory).sort(),
    );
  });

  test("tells an area from any other string", () => {
    expect(isCategory("research")).toBe(true);
    expect(isCategory("toString")).toBe(false);
    expect(isCategory("nonsense")).toBe(false);
  });
});

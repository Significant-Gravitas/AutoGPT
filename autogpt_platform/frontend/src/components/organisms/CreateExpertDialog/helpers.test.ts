import { describe, expect, test } from "vitest";
import {
  budgetErrorFor,
  EMPTY_FORM,
  formForRole,
  getExpertLimitCode,
  parseBudget,
  toCreateRequest,
  VOICE_SAMPLES,
  type CreateExpertForm,
} from "./helpers";

function form(changes: Partial<CreateExpertForm> = {}): CreateExpertForm {
  return { ...EMPTY_FORM, name: "Nova", ...changes };
}

describe("create expert helpers", () => {
  test("opens on the area a prefill link's role names", () => {
    expect(formForRole("researcher").category).toBe("research");
    expect(formForRole("Chief of staff").category).toBe("general");
    expect(formForRole(null)).toEqual(EMPTY_FORM);
  });

  test("a form with only a name asks for the platform defaults", () => {
    expect(toCreateRequest(form({ name: "  Nova " }), "/nova.png", [])).toEqual(
      {
        name: "Nova",
        role: "Assistant",
        job_title: null,
        color: "amber-300",
        avatar_url: "/nova.png",
        about: null,
        voice_preferences: null,
        weekly_budget: null,
        attachments: [],
      },
    );
  });

  test("the area answers for the role and the color", () => {
    expect(
      toCreateRequest(form({ category: "research" }), "", []),
    ).toMatchObject({
      role: "Researcher",
      color: "lime-300",
      avatar_url: null,
    });
  });

  test("sends the trimmed description and job title", () => {
    expect(
      toCreateRequest(
        form({ about: "  Finds leads.  ", jobTitle: " Market Researcher " }),
        "",
        [],
      ),
    ).toMatchObject({ about: "Finds leads.", job_title: "Market Researcher" });
  });

  test("turns a voice choice into plain guidance", () => {
    expect(
      toCreateRequest(form({ voice: "b" }), "", []).voice_preferences,
    ).toContain(`Preferred writing style: ${VOICE_SAMPLES[1].label}.`);
    expect(
      toCreateRequest(
        form({ voice: "custom", customVoice: "Short. Sharp." }),
        "",
        [],
      ).voice_preferences,
    ).toContain("Short. Sharp.");
    expect(
      toCreateRequest(form({ voice: "custom", customVoice: "  " }), "", [])
        .voice_preferences,
    ).toBeNull();
  });

  test("turns a budget choice into credits", () => {
    function budgetOf(changes: Partial<CreateExpertForm>) {
      return toCreateRequest(form(changes), "", []).weekly_budget;
    }
    expect(budgetOf({ budget: "default" })).toBeNull();
    expect(budgetOf({ budget: "double" })).toBe(1000);
    expect(budgetOf({ budget: "unlimited" })).toBe(0);
    expect(budgetOf({ budget: "custom", customBudget: "$7.50" })).toBe(750);
    // A typed amount is ignored once another choice is made.
    expect(budgetOf({ budget: "default", customBudget: "7.50" })).toBeNull();
  });

  test("only a custom budget can be wrong", () => {
    expect(budgetErrorFor(form({ customBudget: "abc" }))).toBeNull();
    expect(
      budgetErrorFor(form({ budget: "custom", customBudget: "7.50" })),
    ).toBeNull();
    expect(
      budgetErrorFor(form({ budget: "custom", customBudget: "" })),
    ).toContain("Enter a dollar amount");
    expect(
      budgetErrorFor(form({ budget: "custom", customBudget: "abc" })),
    ).toContain("Enter a dollar amount");
  });

  test("sends attachments by kind, source and id only", () => {
    expect(
      toCreateRequest(form(), "", [
        {
          kind: "workflow",
          source: "library",
          id: "library-1",
          name: "Lead finder",
        },
      ]).attachments,
    ).toEqual([{ kind: "workflow", source: "library", id: "library-1" }]);
  });

  test("normalizes and bounds custom budgets", () => {
    expect(parseBudget("5")).toBe(500);
    expect(parseBudget(" $7.50 ")).toBe(750);
    expect(parseBudget("1,000")).toBe(100_000);
    expect(parseBudget(" 0 ")).toBe(0);
    expect(parseBudget("")).toBeNull();
    expect(parseBudget("12.555")).toBeNull();
    expect(parseBudget("-1")).toBeNull();
    expect(parseBudget("10001")).toBeNull();
  });

  test("rejects misplaced thousands separators in a custom budget", () => {
    expect(parseBudget("1,2")).toBeNull();
    expect(parseBudget("12,34")).toBeNull();
    expect(parseBudget("1,0000")).toBeNull();
    expect(parseBudget(",500")).toBeNull();
    expect(parseBudget("$1,234.56")).toBe(123_456);
  });

  test("extracts a structured expert-limit code safely", () => {
    expect(
      getExpertLimitCode({
        detail: { code: "raised_expert_lifetime_limit", limit: 100 },
      }),
    ).toBe("raised_expert_lifetime_limit");
    expect(getExpertLimitCode({ detail: "legacy error" })).toBeNull();
    expect(getExpertLimitCode(null)).toBeNull();
  });
});

import { describe, expect, it } from "vitest";

import { planOf } from "@/app/(platform)/settings/billing/__tests__/org-billing-fixtures";

import { emailNote } from "../autogpt-message";

const NOTHING_BOUGHT =
  "Nothing is bought here. A person at AutoGPT replies by email and sets it up.";

// Home reminds of a renewal before the plan has stopped, when nothing is off.
describe("What follows an email about the plan, away from Billing", () => {
  it.each([
    ["ended", " Acme then switches back on by itself."],
    ["grace", ""],
    ["active", ""],
  ] as const)("a renewal while the plan is %s", (state, follows) => {
    expect(
      emailNote({
        topic: "time",
        plan: planOf({ state }),
        orgName: "Acme",
        isOnBilling: false,
      }),
    ).toBe(NOTHING_BOUGHT + follows);
  });
});

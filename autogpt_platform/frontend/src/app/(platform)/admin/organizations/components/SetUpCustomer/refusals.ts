import type { RefusalCode } from "../../failures";

export type Step = "buyer" | "plan" | "review";

interface Place {
  step: Step;
  /** The field it is about, by the end of its id. */
  field?: "invoice" | "last-day";
  /** The account isn't the one that was checked. */
  isCheckedAgain?: boolean;
}

const PLACES: Partial<Record<RefusalCode, Place>> = {
  account_changed: { step: "buyer", isCheckedAgain: true },
  several_accounts: { step: "buyer" },
  account_being_erased: { step: "buyer" },
  account_cannot_sign_in: { step: "buyer" },
  character_in_address: { step: "buyer" },
  setup_already_waiting: { step: "buyer" },
  invoice_used: { step: "plan", field: "invoice" },
  invoice_on_a_setup: { step: "plan", field: "invoice" },
  last_day_passed: { step: "plan", field: "last-day" },
  owns_that_name: { step: "plan" },
  owns_one_with_a_plan: { step: "plan" },
  owns_one_somebody_else_created: { step: "plan" },
  organization_unavailable: { step: "plan" },
};

/** The step that a refusal is about, to open it again. */
export function placeRefusal(code: RefusalCode | null): Place {
  return (code && PLACES[code]) ?? { step: "review" };
}

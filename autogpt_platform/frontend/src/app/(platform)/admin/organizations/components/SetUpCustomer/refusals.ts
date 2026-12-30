export type Step = "buyer" | "plan" | "review";

interface Place {
  step: Step;
  /** The field it is about, by the end of its id. */
  field?: "invoice" | "last-day";
  /** The account isn't the one that was checked. */
  isCheckedAgain?: boolean;
}

// By the server's own sentences (customer_setup_admin.py,
// customer_setup_account.py and customer_setup_destination.py), as it gives a
// refusal no other name.
const PLACES: [RegExp, Place][] = [
  [/changed meanwhile/, { step: "buyer", isCheckedAgain: true }],
  [
    /already waiting|More than one account|has a character that|is being erased/,
    { step: "buyer" },
  ],
  [/payment reference/, { step: "plan", field: "invoice" }],
  [/last day has already passed/, { step: "plan", field: "last-day" }],
  [
    /^This account (already )?owns|^That organization can't take/,
    { step: "plan" },
  ],
];

/** The step that a refusal is about, to open it again. */
export function placeRefusal(message: string): Place {
  return (
    PLACES.find(([sentence]) => sentence.test(message))?.[1] ?? {
      step: "review",
    }
  );
}

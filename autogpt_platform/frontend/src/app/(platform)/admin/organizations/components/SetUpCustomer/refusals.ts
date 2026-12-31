export type Step = "buyer" | "plan" | "review";

interface Place {
  step: Step;
  /** The field it is about, by the end of its id. */
  field?: "invoice" | "last-day";
  /** The account isn't the one that was checked. */
  isCheckedAgain?: boolean;
}

// By the start of the server's own sentences (customer_setup_admin.py,
// customer_setup_account.py and customer_setup_destination.py), as it gives a
// refusal no other name. Further on, one can hold a company's name.
const PLACES: [RegExp, Place][] = [
  [
    /^The account that signs in with this address changed meanwhile/,
    { step: "buyer", isCheckedAgain: true },
  ],
  [/^A setup for this address is already waiting/, { step: "buyer" }],
  [/^More than one account signs in with this address/, { step: "buyer" }],
  [/^(The email|Email) has a character that/, { step: "buyer" }],
  [/^This account is being erased/, { step: "buyer" }],
  [
    /^This payment reference (was|is) already/,
    { step: "plan", field: "invoice" },
  ],
  [
    /^The plan's last day has already passed/,
    { step: "plan", field: "last-day" },
  ],
  [/^This account (already )?owns/, { step: "plan" }],
  [/^That organization can't take/, { step: "plan" }],
];

/** The step that a refusal is about, to open it again. */
export function placeRefusal(message: string): Place {
  return (
    PLACES.find(([sentence]) => sentence.test(message))?.[1] ?? {
      step: "review",
    }
  );
}

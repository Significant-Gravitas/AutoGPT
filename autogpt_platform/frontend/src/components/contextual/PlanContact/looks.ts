// How the button that writes to somebody about a plan looks, by where it is.
export const LOOKS = {
  // Beside other buttons, on Billing.
  button: {
    variant: "secondary",
    size: "small",
    className: "shrink-0",
    hasIcon: true,
  },
  // In Billing's card of a plan that has stopped, where it is the one thing to
  // do.
  prominent: {
    variant: "primary",
    size: "small",
    className: "max-sm:w-full",
    hasIcon: true,
  },
  // In Home's card.
  card: {
    variant: "primary",
    size: "small",
    className: undefined,
    hasIcon: true,
  },
  // At the end of Home's strip.
  strip: {
    variant: "link-quiet",
    size: "inline",
    className: "shrink-0",
    hasIcon: false,
  },
  // At the end of a sentence.
  link: {
    variant: "link",
    size: "inline-xs",
    className: "whitespace-nowrap",
    hasIcon: false,
  },
  // Beside a sentence, not at its end, so not underlined.
  "quiet-link": {
    variant: "link-quiet",
    size: "inline-xs",
    className: "shrink-0 whitespace-nowrap",
    hasIcon: false,
  },
} as const;

export type PlanContactLook = keyof typeof LOOKS;

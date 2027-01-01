// 100 credits are $1.
const CREDITS_PER_DOLLAR = 100;
// The most the server adds at once.
const MAX_CREDITS = 100_000_000;
export const INVOICE_MAX_LENGTH = 200;

/** The credits that typed dollars pay for, or null when they aren't an amount
 * that can be added. */
export function parseDollars(value: string) {
  const match = /^(\d+)(?:\.(\d{0,2}))?$/.exec(value.trim());
  if (!match) return null;
  const [, whole, cents = ""] = match;
  const credits =
    Number(whole) * CREDITS_PER_DOLLAR + Number(cents.padEnd(2, "0"));
  return credits >= 1 && credits <= MAX_CREDITS ? credits : null;
}

const DOLLAR_FORMAT = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
});

export function formatDollars(credits: number) {
  return DOLLAR_FORMAT.format(credits / CREDITS_PER_DOLLAR);
}

/** For the field staff type dollars in: "2500", and "12.50" with cents. */
export function toDollars(credits: number) {
  const cents = credits % CREDITS_PER_DOLLAR;
  const whole = (credits - cents) / CREDITS_PER_DOLLAR;
  return cents ? `${whole}.${String(cents).padStart(2, "0")}` : String(whole);
}

export function formatCreditCount(credits: number) {
  return `${credits.toLocaleString("en-US")} ${credits === 1 ? "credit" : "credits"}`;
}

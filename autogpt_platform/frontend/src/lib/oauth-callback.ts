/** Why somebody came back from a service without a sign-in. */
export type CallbackFailure = "canceled" | "refused" | "failed";

// A service's own "Cancel": the standard's code (RFC 6749, 4.1.2.1), then
// LinkedIn's two.
const CANCELED = new Set([
  "access_denied",
  "user_cancelled_login",
  "user_cancelled_authorize",
]);

// The service turned this account away: Google's codes for an account its
// company doesn't let sign in here.
const REFUSED = new Set(["admin_policy_enforced", "org_internal"]);

/** For the `error` a service sent somebody back with. What isn't known to be
 *  the person's or the service's choice, such as a service that is down or a
 *  wrong set-up of ours, only failed. */
export function callbackFailureOf(error: string | null): CallbackFailure {
  if (error && CANCELED.has(error)) return "canceled";
  return error && REFUSED.has(error) ? "refused" : "failed";
}

/** A sign-in the callback page reports as failed. */
export class OAuthCallbackError extends Error {
  readonly reason: CallbackFailure;
  /** What the callback page says itself, where it knows more. */
  readonly explanation: string | null;

  constructor(reason: unknown, explanation: unknown) {
    const said = typeof explanation === "string" && explanation;
    super(said || "OAuth authentication failed");
    this.name = "OAuthCallbackError";
    this.reason =
      reason === "canceled" || reason === "refused" ? reason : "failed";
    this.explanation = said || null;
  }
}

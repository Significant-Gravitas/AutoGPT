/**
 * Environment-driven signup gating.
 *
 * Replaces the old DB-level allowlist (a Postgres trigger on `auth.users`,
 * cloud-infra-only). Going forward, signup gating is pure env config so each
 * environment controls it independently with no schema/data:
 *
 *   AUTH_ALLOW_NEW_ACCOUNTS  "false" blocks ALL new signups. Default: open.
 *   AUTH_SIGNUP_ALLOWLIST    comma-separated allowed emails and `@domains`.
 *                            Empty/unset = no allowlist (open). When set,
 *                            only matching emails may create an account.
 *   AUTH_ENFORCE_ALLOWLIST_ON_SIGN_IN
 *                            "true" holds every sign-in to the allowlist too,
 *                            so an account that isn't on it can't sign in.
 *                            Default: off. No effect without an allowlist.
 *
 * Prod leaves both unset → open signup. Dev/preview sets AUTH_SIGNUP_ALLOWLIST
 * so randoms can't sign up on a public preview URL.
 *
 * Enforced in auth.ts: in `hooks.before` for an email/password signup, so it
 * answers alike whether or not the address already has an account, and in
 * `databaseHooks.user.create.before` for a first OAuth sign-in. Sign-ins are
 * checked in `databaseHooks.session.create.before`; sessions that already exist
 * are not. The one-time data migration inserts via raw SQL, bypassing it.
 *
 * Migrating an existing `allowed_users` table to the env var:
 *   psql -tAc "select string_agg(email, ',') from allowed_users" \
 *     → paste into AUTH_SIGNUP_ALLOWLIST.
 */

export interface SignupGateConfig {
  allowNewAccounts: boolean;
  allowlist: string[];
  enforceOnSignIn: boolean;
}

// Better Auth sends an OAuth callback's refusal on to the error page only when
// it carries a code; the frontend's `isWaitlistError()` matches the message.
export const SIGN_UP_NOT_ALLOWED_CODE = "SIGN_UP_NOT_ALLOWED";
export const SIGN_IN_NOT_ALLOWED_CODE = "SIGN_IN_NOT_ALLOWED";

const DISABLED_MESSAGE =
  "New account registration is not allowed at this time.";
const NOT_ALLOWLISTED_MESSAGE =
  "This email address is not allowed to register. Please contact support for assistance.";
export const SIGN_IN_NOT_ALLOWED_MESSAGE =
  "This email address is not allowed to sign in here. Please contact support for assistance.";

export function parseAllowlist(raw: string | undefined | null): string[] {
  if (!raw) return [];
  return raw
    .split(",")
    .map((entry) => entry.trim().toLowerCase())
    .filter(Boolean);
}

export function readSignupGateConfig(
  env: Record<string, string | undefined> = process.env,
): SignupGateConfig {
  return {
    // Only an explicit "false" disables; anything else (incl. unset) is open.
    allowNewAccounts: env.AUTH_ALLOW_NEW_ACCOUNTS !== "false",
    allowlist: parseAllowlist(env.AUTH_SIGNUP_ALLOWLIST),
    enforceOnSignIn: env.AUTH_ENFORCE_ALLOWLIST_ON_SIGN_IN === "true",
  };
}

export interface SignupDecision {
  allowed: boolean;
  /** Human message; phrased so the frontend `isWaitlistError()` catches it. */
  reason?: string;
}

export function isSignupAllowed(
  email: string,
  config: SignupGateConfig,
): SignupDecision {
  if (!config.allowNewAccounts) {
    return { allowed: false, reason: DISABLED_MESSAGE };
  }

  return isAllowlisted(email, config.allowlist)
    ? { allowed: true }
    : { allowed: false, reason: NOT_ALLOWLISTED_MESSAGE };
}

export function holdsSignInsToAllowlist(config: SignupGateConfig): boolean {
  return config.enforceOnSignIn && config.allowlist.length > 0;
}

// AUTH_ALLOW_NEW_ACCOUNTS is about new accounts, so it never stops a sign-in.
export function isSignInAllowed(
  email: string,
  config: SignupGateConfig,
): boolean {
  return (
    !holdsSignInsToAllowlist(config) || isAllowlisted(email, config.allowlist)
  );
}

function isAllowlisted(email: string, allowlist: string[]): boolean {
  // No allowlist configured → open (the prod default).
  if (allowlist.length === 0) return true;

  const normalized = email.trim().toLowerCase();
  const atIndex = normalized.lastIndexOf("@");
  const domain = atIndex >= 0 ? normalized.slice(atIndex) : "";

  return allowlist.some((entry) =>
    entry.startsWith("@") ? entry === domain : entry === normalized,
  );
}

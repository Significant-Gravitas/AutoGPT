// No native imports, so tests can load this without a phone.
import {
  NO_APP_SESSION_CODE,
  PROVIDER_ERROR_CODE,
  type SignInFailure,
  type SocialProvider,
} from "@/lib/auth/sessionHelpers";

export type SignInMethod = "email" | SocialProvider;

const PROVIDER_NAMES: Record<SocialProvider, string> = {
  apple: "Apple",
  google: "Google",
  microsoft: "Microsoft",
};

// A provider account that may not join the account already using its
// address: the auth service's own refusal (403, this code), or Better Auth's
// (401 OAUTH_LINK_ERROR, these words).
const NOT_LINKED_CODE = "account_not_linked";
const NOT_LINKED = /^account[ _]not[ _]linked$/i;

/** What the login screen says when a sign-in fails; null means it threw. */
export function signInErrorCopy(
  failure: SignInFailure | null,
  method: SignInMethod,
) {
  if (method !== "email" && failure?.code === PROVIDER_ERROR_CODE) {
    return `Couldn't sign in with ${PROVIDER_NAMES[method]}. Try again.`;
  }
  if (!failure?.status) {
    return "Can't reach AutoGPT. Check your connection and try again.";
  }
  if (failure.code === NO_APP_SESSION_CODE) {
    return "This server can't sign the app in yet. Update it and try again.";
  }
  if (method === "email") return emailErrorCopy(failure);
  return socialErrorCopy(failure, PROVIDER_NAMES[method]);
}

function emailErrorCopy(failure: SignInFailure) {
  if (failure.code === "EMAIL_NOT_VERIFIED") {
    return "Verify your email first. Open the link we sent you, then sign in here.";
  }
  if (failure.status === 401) return "Wrong email or password.";
  return failure.message || "You can't sign in right now. Try again later.";
}

function socialErrorCopy(failure: SignInFailure, provider: string) {
  if (failure.status === 404) {
    return `This server doesn't offer ${provider} sign-in yet. Sign in with your email and password.`;
  }
  // Also what an address the provider didn't confirm gets, so it doesn't say
  // whether an account uses the address.
  if (isNotLinked(failure)) {
    return `Couldn't sign you in with that ${provider} account. If you already have an AutoGPT account, sign in with your email and password.`;
  }
  if (failure.code === "OAUTH_LINK_ERROR") {
    return `Couldn't sign in with ${provider}. Try again, or sign in with your email and password.`;
  }
  if (failure.status === 401 || failure.status === 400) {
    return `Couldn't sign in with ${provider}. Try again.`;
  }
  return failure.message || "You can't sign in right now. Try again later.";
}

function isNotLinked(failure: SignInFailure) {
  if (failure.code === NOT_LINKED_CODE) return true;
  return (
    failure.code === "OAUTH_LINK_ERROR" && NOT_LINKED.test(failure.message ?? "")
  );
}

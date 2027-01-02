import { toast as sonnerToast } from "sonner";

import { toast } from "@/components/molecules/Toast/use-toast";
import { readErrorDetail } from "@/lib/error-detail";
import { getErrorStatus } from "@/lib/mcp-errors";
import { OAuthCallbackError } from "@/lib/oauth-callback";
import {
  OAUTH_ERROR_FLOW_CANCELED,
  OAUTH_ERROR_FLOW_TIMED_OUT,
  OAUTH_ERROR_POPUP_BLOCKED,
  OAUTH_ERROR_POPUP_BLOCKED_NO_TAB,
  OAUTH_ERROR_UNSAFE_LOGIN_URL,
  OAUTH_ERROR_WINDOW_CLOSED,
} from "@/lib/oauth-popup";

// The next try's message takes the place of one that stays.
const REPLACE_KEY = "sign-in-failure";

interface SignInFailure {
  title: string;
  description: string;
  /** Red, for what went wrong; black for what nobody did wrong. */
  variant?: "destructive";
  /** Without one it goes by itself. */
  duration?: number;
  replaceKey: string;
}

/**
 * What to tell somebody whose sign-in with `service` came to nothing, as a
 * message for `toast`. The title says who ended it, where the page knows. Null
 * when they ended it on our own page: they know.
 */
export function signInFailure(
  error: unknown,
  service: string,
): SignInFailure | null {
  if (error instanceof OAuthCallbackError) {
    if (error.reason === "canceled" && !error.explanation)
      return notFinished(service);
    if (error.reason === "refused" && !error.explanation)
      return wentWrong(
        `${service} refused the sign-in`,
        "Nothing changed. Try again, or sign in with another account.",
      );
    return didNotWork(service, error.explanation);
  }
  const reason = error instanceof Error ? error.message : error;
  switch (reason) {
    case OAUTH_ERROR_FLOW_CANCELED:
      return null;
    case OAUTH_ERROR_WINDOW_CLOSED:
      return notFinished(service);
    // Closing a service's window mostly ends here too: the page can't see it.
    case OAUTH_ERROR_FLOW_TIMED_OUT:
      return {
        title: `The ${service} sign-in wasn't finished in time`,
        description: "Nothing changed. Try again whenever you like.",
        duration: Infinity,
        replaceKey: REPLACE_KEY,
      };
    case OAUTH_ERROR_POPUP_BLOCKED_NO_TAB:
      return wentWrong("Your browser blocked the sign-in window", reason);
    // Trying again doesn't help there.
    case OAUTH_ERROR_UNSAFE_LOGIN_URL:
      return didNotWork(service, reason);
    default:
      return didNotWork(service, serverReason(error));
  }
}

function notFinished(service: string): SignInFailure {
  return {
    title: `The ${service} sign-in wasn't finished`,
    description: "Nothing changed. Try again whenever you like.",
    replaceKey: REPLACE_KEY,
  };
}

function didNotWork(service: string, why: string | null) {
  return wentWrong(
    `The ${service} sign-in didn't work`,
    why ?? "Nothing changed. Please try again.",
  );
}

function wentWrong(title: string, description: string): SignInFailure {
  return {
    title,
    description,
    variant: "destructive",
    duration: Infinity,
    replaceKey: REPLACE_KEY,
  };
}

// An answer of our server carries a status or its body; anything else thrown on
// the way has no words meant for people.
function serverReason(error: unknown) {
  if (typeof error !== "object" || error === null) return null;
  if (error instanceof Error && !("status" in error)) return null;
  const { message, response } = error as {
    message?: unknown;
    response?: unknown;
  };
  const said = readErrorDetail(response) ?? readErrorDetail(error);
  if (said) return said;
  // A body without words turns into this text on its way into an error.
  return typeof message === "string" && message !== "[object Object]"
    ? message || null
    : null;
}

/** Both sentences as one line, where a message stands in the page itself. */
export function inOneLine({
  title,
  description,
}: Pick<SignInFailure, "title" | "description">) {
  return `${title}. ${description}`;
}

/** Whether our server may have made the connection although its answer never
 *  came: the network dropped, or what stands before the server gave up. */
export function isAnswerLost(error: unknown) {
  const status = getErrorStatus(error);
  return status === null || [502, 503, 504].includes(status);
}

/** For that: nobody can say that nothing changed. */
export function signInUnknown(service: string): SignInFailure {
  return wentWrong(
    `We don't know whether ${service} is connected now`,
    "The answer got lost. Look for it in your connections before you try again.",
  );
}

/** Says so as a message. */
export function toastSignInFailure(error: unknown, service: string) {
  const failure = signInFailure(error, service);
  if (failure) toast(failure);
}

/** The same for a sign-in that was handed to our server, whose answer can get
 *  lost. Returns whether it did: the lists may be out of date then. */
export function showHandedOverFailure(
  error: unknown,
  service: string,
  sayInPage: (line: string) => void,
) {
  if (isAnswerLost(error)) {
    sayInPage(inOneLine(signInUnknown(service)));
    return true;
  }
  showSignInFailure(error, service, sayInPage);
  return false;
}

/** Says so where the sign-in was started: what went wrong through `sayInPage`,
 *  what nobody did wrong as a message. */
export function showSignInFailure(
  error: unknown,
  service: string,
  sayInPage: (line: string) => void,
) {
  const failure = signInFailure(error, service);
  if (failure?.variant === "destructive") sayInPage(inOneLine(failure));
  else if (failure) toast(failure);
}

/** Takes the last one's message away: as somebody signs in again, and once
 *  they are connected, it no longer says how things are. */
export function clearSignInFailure() {
  sonnerToast.dismiss(REPLACE_KEY);
}

/** The sign-in opened in a tab, because the browser blocked its window. */
export const SIGN_IN_OPENED_IN_TAB = {
  title: "The sign-in opened in a new tab",
  description: OAUTH_ERROR_POPUP_BLOCKED,
};

/** What to call a server that is known by its address alone. */
export function serverNameOf(url: string) {
  try {
    return new URL(url).hostname;
  } catch {
    return url;
  }
}

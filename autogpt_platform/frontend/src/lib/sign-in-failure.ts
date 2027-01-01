import {
  OAUTH_ERROR_FLOW_CANCELED,
  OAUTH_ERROR_FLOW_TIMED_OUT,
  OAUTH_ERROR_POPUP_BLOCKED,
  OAUTH_ERROR_POPUP_BLOCKED_NO_TAB,
  OAUTH_ERROR_WINDOW_CLOSED,
} from "@/lib/oauth-popup";
import { getErrorMessage } from "@/lib/mcp-errors";

/** What the callback pages report when somebody comes back from the service
 *  without a sign-in. */
const CANCELED_THERE = "The sign-in was canceled";
const REFUSED_THERE = "The service refused the sign-in";
const CAME_BACK_EMPTY = "The sign-in didn't work";

/** For the `error` a service sent somebody back with; its "Cancel" sends
 *  `access_denied` (RFC 6749, 4.1.2.1). Null when it sent none, nor a code. */
export function reportedByService(error: string | null) {
  if (!error) return CAME_BACK_EMPTY;
  return error === "access_denied" ? CANCELED_THERE : REFUSED_THERE;
}

interface SignInFailure {
  title: string;
  description: string;
  /** Red, for what went wrong; black for what nobody did wrong. */
  variant?: "destructive";
  /** Without one it goes by itself. */
  duration?: number;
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
  switch (error instanceof Error ? error.message : error) {
    case OAUTH_ERROR_FLOW_CANCELED:
      return null;
    case CANCELED_THERE:
    case OAUTH_ERROR_WINDOW_CLOSED:
      return {
        title: `The ${service} sign-in wasn't finished`,
        description: "Nothing changed. Try again whenever you like.",
      };
    // Closing a service's window mostly ends here too: the page can't see it.
    case OAUTH_ERROR_FLOW_TIMED_OUT:
      return {
        title: `The ${service} sign-in wasn't finished in time`,
        description: "Nothing changed. Try again whenever you like.",
        duration: Infinity,
      };
    case REFUSED_THERE:
      return wentWrong(
        `${service} refused the sign-in`,
        "Nothing changed. Try again, or sign in with another account.",
      );
    case OAUTH_ERROR_POPUP_BLOCKED_NO_TAB:
      return wentWrong(
        "Your browser blocked the sign-in window",
        OAUTH_ERROR_POPUP_BLOCKED_NO_TAB,
      );
    default:
      return wentWrong(
        `The ${service} sign-in didn't work`,
        serverReason(error) ?? "Nothing changed. Please try again.",
      );
  }
}

function wentWrong(title: string, description: string): SignInFailure {
  return { title, description, variant: "destructive", duration: Infinity };
}

// An answer of our server carries a status or its body; anything else thrown on
// the way has no words meant for people.
function serverReason(error: unknown) {
  if (typeof error !== "object" || error === null) return null;
  if (error instanceof Error && !("status" in error)) return null;
  return getErrorMessage(error, "") || null;
}

/** Both sentences as one line, where a message stands in the page itself. */
export function inOneLine({ title, description }: SignInFailure) {
  return `${title}. ${description}`;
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

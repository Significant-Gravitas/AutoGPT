/**
 * Shared utility for OAuth popup flows with cross-origin support.
 *
 * Handles BroadcastChannel, postMessage, and localStorage polling
 * to reliably receive OAuth callback results even when COOP headers
 * sever the window.opener relationship.
 */

import { OAuthCallbackError } from "@/lib/oauth-callback";

const DEFAULT_TIMEOUT_MS = 5 * 60 * 1000; // 5 minutes
const LOCAL_CALLBACK_GRACE_MS = 500;

export const OAUTH_ERROR_WINDOW_CLOSED = "Sign-in window was closed";
export const OAUTH_ERROR_FLOW_CANCELED = "OAuth flow was canceled";
export const OAUTH_ERROR_FLOW_TIMED_OUT = "OAuth flow timed out";
export const OAUTH_ERROR_POPUP_BLOCKED =
  "Your browser blocked the window. If you don't see the tab, allow pop-ups for this site and try again.";
export const OAUTH_ERROR_POPUP_BLOCKED_NO_TAB =
  "Allow pop-ups for this site, then try again.";
export const OAUTH_ERROR_UNSAFE_LOGIN_URL =
  "The sign-in link is not a web address, so it was not opened.";

export type OAuthPopupResult = {
  code: string;
  state: string;
  /** RFC 9207 issuer identifier from the authorization response, if sent. */
  iss?: string;
};

export type OAuthPopupOptions = {
  /** State token to validate against incoming messages */
  stateToken: string;
  /**
   * A window pre-opened via {@link preOpenOAuthPopup} synchronously inside the
   * user-gesture handler, before any `await`. iOS Safari discards the gesture
   * context at the first async break, so a `window.open()` issued after an
   * `await` (e.g. after fetching the login URL) is always blocked — callers
   * that need to do async work before knowing the login URL must pre-open the
   * window and pass it here. `null` means the browser blocked even the
   * synchronous open; the new-tab fallback is used. When omitted, the window
   * is opened inline as before.
   */
  preOpenedWindow?: Window | null;
  /**
   * Use BroadcastChannel + localStorage polling on top of postMessage. Needed
   * whenever `window.opener` may not survive (cross-origin OAuth providers
   * stripped by COOP headers, popup-blocked → new-tab fallback, etc.).
   */
  useCrossOriginListeners?: boolean;
  /**
   * The entire popup flow stays on this origin, including its callback.
   * Enables close detection without disabling cross-tab result delivery.
   * Do not set this for a local URL that redirects to an OAuth provider.
   */
  sameOriginFlow?: boolean;
  /** BroadcastChannel name (default: "oauth_popup") */
  broadcastChannelName?: string;
  /** localStorage key for cross-origin fallback (default: "oauth_popup_result") */
  localStorageKey?: string;
  /** Message types to accept (default: ["oauth_popup_result", "mcp_oauth_result"]) */
  acceptMessageTypes?: string[];
  /** Timeout in ms (default: 5 minutes) */
  timeout?: number;
  /** Same-origin endpoint that cancels provider-side pending state on abort */
  cancelUrl?: string | null;
};

type Cleanup = {
  /** Abort the OAuth flow and close the popup */
  abort: (reason?: string) => void;
  /** The AbortController signal */
  signal: AbortSignal;
};

/**
 * Opens the blank OAuth window synchronously and returns its handle (null when
 * the browser blocks it). Must be called directly from a user-gesture handler
 * (click/tap), before any `await` — browsers, most strictly iOS Safari, block
 * `window.open()` once the gesture context is lost across an async break.
 */
export function preOpenOAuthPopup(): Window | null {
  const width = 500;
  const height = 700;
  const left = window.screenX + (window.outerWidth - width) / 2;
  const top = window.screenY + (window.outerHeight - height) / 2;
  return window.open(
    "about:blank",
    "_blank",
    `width=${width},height=${height},left=${left},top=${top},popup=true,scrollbars=yes`,
  );
}

/**
 * Opens an OAuth popup and sets up listeners for the callback result.
 *
 * Opens a blank popup synchronously (to avoid popup blockers) — or adopts the
 * caller's `preOpenedWindow` when given — then navigates it to the login URL.
 * Returns a promise that resolves with the OAuth code/state.
 *
 * @param loginUrl - The OAuth authorization URL to navigate to
 * @param options - Configuration for message handling
 * @returns Object with `promise` (resolves with OAuth result) and `abort` (cancels flow)
 */
export function openOAuthPopup(
  loginUrl: string,
  options: OAuthPopupOptions,
): {
  promise: Promise<OAuthPopupResult>;
  cleanup: Cleanup;
  /**
   * True iff the browser refused the popup and we fell back to opening the
   * login URL in a new tab. Callers should surface a hint to the user (the
   * tab can be easy to miss) and offer a retry path.
   */
  popupBlocked: boolean;
  /**
   * True iff the new-tab fallback was refused too — no window exists at all
   * and the promise has already rejected. Callers must NOT show the
   * popupBlocked "opened in a new tab" hint in this case; the rejection
   * already carries the correct allow-popups-and-retry message.
   */
  fallbackBlocked: boolean;
} {
  const {
    stateToken,
    preOpenedWindow,
    useCrossOriginListeners = false,
    sameOriginFlow = false,
    broadcastChannelName = "oauth_popup",
    localStorageKey = "oauth_popup_result",
    acceptMessageTypes = ["oauth_popup_result", "mcp_oauth_result"],
    timeout = DEFAULT_TIMEOUT_MS,
    cancelUrl,
  } = options;

  // The window we are about to navigate is still on our own origin, so a
  // `javascript:` login URL would run as us — and a login URL can come from a
  // third party's OAuth metadata. Thrown before any window is opened or
  // adopted, so the caller's pre-opened window is still theirs to close.
  if (!isHTTPURL(loginUrl)) throw new Error(OAUTH_ERROR_UNSAFE_LOGIN_URL);

  const controller = new AbortController();

  // Adopt the caller's pre-opened window when given (required on iOS Safari,
  // where window.open only works synchronously inside the gesture handler);
  // otherwise open it now — still synchronous from the caller's perspective,
  // so the gesture context is intact when openOAuthPopup itself is called
  // straight from a click handler.
  const popup =
    preOpenedWindow !== undefined ? preOpenedWindow : preOpenOAuthPopup();
  let activeWindow = popup;

  let popupBlocked = false;
  let fallbackBlocked = false;
  if (popup && !popup.closed) {
    popup.location.href = loginUrl;
  } else {
    // Popup was blocked — open in new tab as fallback so the OAuth flow can
    // still complete via postMessage / BroadcastChannel / localStorage poll.
    popupBlocked = true;
    const fallback = window.open(loginUrl, "_blank");
    activeWindow = fallback;
    // The fallback open can be blocked too — iOS Safari blocks every
    // window.open() after an async break, so when the caller pre-opened
    // (and lost) the window, this open has no gesture context either. No
    // window exists at all then, so no result can ever arrive.
    fallbackBlocked = !fallback || fallback.closed;
  }

  let cancelRequested = false;
  function cancelServerAttempt() {
    if (!cancelUrl || cancelRequested) return;
    cancelRequested = true;
    try {
      const url = new URL(cancelUrl, window.location.origin);
      if (url.origin !== window.location.origin) return;
      void fetch(url.toString(), {
        method: "POST",
        credentials: "same-origin",
        keepalive: true,
      }).catch(() => {});
    } catch {}
  }

  // Close popup and cancel provider-side pending state on abort
  controller.signal.addEventListener("abort", () => {
    if (controller.signal.reason !== "completed") cancelServerAttempt();
    if (activeWindow && !activeWindow.closed) activeWindow.close();
  });

  // Scope the localStorage key by stateToken so concurrent OAuth flows do
  // not race for a single shared slot. Each flow only reads/writes its own
  // key, so a poller cannot destructively consume a result intended for a
  // different flow. BroadcastChannel is pub/sub so it doesn't need scoping.
  const scopedLocalStorageKey = `${localStorageKey}_${stateToken}`;

  // Clear any stale localStorage entry for this specific flow only.
  if (useCrossOriginListeners) {
    try {
      localStorage.removeItem(scopedLocalStorageKey);
    } catch {}
  }

  const promise = new Promise<OAuthPopupResult>((resolve, reject) => {
    let handled = false;

    // Both the popup and the new-tab fallback were blocked — no window
    // exists, so no result can ever arrive. Fail fast instead of hanging
    // until the timeout while the UI claims a tab opened. Retrying from a
    // fresh tap (the connect button is re-enabled once this rejects) gets a
    // new user-gesture context.
    if (fallbackBlocked) {
      handled = true;
      reject(new Error(OAUTH_ERROR_POPUP_BLOCKED_NO_TAB));
      controller.abort("popup_blocked");
      return;
    }

    const handleResult = (data: any) => {
      if (handled) return; // Prevent double-handling

      // Validate message type
      const messageType = data?.message_type ?? data?.type;
      if (!messageType || !acceptMessageTypes.includes(messageType)) return;

      // Validate state token
      if (data.state !== stateToken) {
        // State mismatch — this message is for a different listener. Ignore silently.
        return;
      }

      handled = true;

      if (!data.success) {
        reject(new OAuthCallbackError(data.reason, data.message));
      } else {
        resolve({
          code: data.code,
          state: data.state,
          iss: typeof data.iss === "string" ? data.iss : undefined,
        });
      }

      controller.abort("completed");
    };

    function consumeStoredResult() {
      try {
        const stored = localStorage.getItem(scopedLocalStorageKey);
        if (stored) {
          const data = JSON.parse(stored);
          localStorage.removeItem(scopedLocalStorageKey);
          handleResult(data);
        }
      } catch {}
    }

    // Listener: postMessage (works for same-origin popups)
    window.addEventListener(
      "message",
      (event: MessageEvent) => {
        if (typeof event.data === "object") {
          handleResult(event.data);
        }
      },
      { signal: controller.signal },
    );

    // Cross-origin listeners for MCP OAuth
    if (useCrossOriginListeners) {
      // Listener: BroadcastChannel (works across tabs/popups without opener)
      try {
        const bc = new BroadcastChannel(broadcastChannelName);
        bc.onmessage = (event) => handleResult(event.data);
        controller.signal.addEventListener("abort", () => bc.close());
      } catch {}

      // Listener: localStorage polling (most reliable cross-tab fallback)
      const pollInterval = setInterval(consumeStoredResult, 500);
      controller.signal.addEventListener("abort", () =>
        clearInterval(pollInterval),
      );
    }

    // A device flow can keep its popup local while opening verification in
    // another window. Only its explicit lifetime guarantee permits polling
    // alongside cross-tab delivery; a local initial URL alone is not enough.
    let localFlow = false;
    if (sameOriginFlow) {
      try {
        localFlow =
          new URL(loginUrl, window.location.href).origin ===
          window.location.origin;
      } catch {}
    }
    const watchedWindow = localFlow
      ? activeWindow
      : !popupBlocked && !useCrossOriginListeners
        ? popup
        : null;
    // Cross-origin providers can sever the handle with COOP while their
    // window stays open. Keep awaiting their callback, timeout or explicit
    // abort; no close-based deadline is safe for those flows.
    if (watchedWindow) {
      function rejectClosedWindow() {
        if (handled) return;
        if (useCrossOriginListeners) consumeStoredResult();
        if (handled) return;
        handled = true;
        reject(new Error(OAUTH_ERROR_WINDOW_CLOSED));
        controller.abort("popup_closed");
      }

      const closedPollInterval = setInterval(() => {
        if (watchedWindow.closed && !handled) {
          clearInterval(closedPollInterval);
          if (useCrossOriginListeners) consumeStoredResult();
          if (handled) return;
          if (localFlow && useCrossOriginListeners) {
            // The callback queues messages before closing even if storage fails.
            const closeTimeout = setTimeout(
              rejectClosedWindow,
              LOCAL_CALLBACK_GRACE_MS,
            );
            controller.signal.addEventListener("abort", () =>
              clearTimeout(closeTimeout),
            );
          } else {
            rejectClosedWindow();
          }
        }
      }, 500);
      controller.signal.addEventListener("abort", () =>
        clearInterval(closedPollInterval),
      );
    }

    // Reject on abort (e.g. from cancel button in the waiting modal)
    controller.signal.addEventListener("abort", () => {
      if (!handled) {
        handled = true;
        reject(new Error(OAUTH_ERROR_FLOW_CANCELED));
      }
    });

    // Timeout
    const timeoutId = setTimeout(() => {
      if (!handled) {
        handled = true;
        reject(new Error(OAUTH_ERROR_FLOW_TIMED_OUT));
        controller.abort("timeout");
      }
    }, timeout);
    controller.signal.addEventListener("abort", () => clearTimeout(timeoutId));
  });

  return {
    promise,
    cleanup: {
      abort: (reason?: string) => controller.abort(reason || "canceled"),
      signal: controller.signal,
    },
    popupBlocked,
    fallbackBlocked,
  };
}

function isHTTPURL(value: string) {
  try {
    // Resolved the way assigning to `location.href` resolves it.
    const url = new URL(value, window.location.href);
    return url.protocol === "https:" || url.protocol === "http:";
  } catch {
    return false;
  }
}

import { NextResponse } from "next/server";
import { callbackFailureOf } from "@/lib/oauth-callback";
import { isNativeState, redirectToNativeApp } from "../native-return";

/**
 * Safely encode a value as JSON for embedding in a script tag.
 * Escapes characters that could break out of the script context to prevent XSS.
 */
function safeJsonStringify(value: unknown): string {
  return JSON.stringify(value)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/&/g, "\\u0026");
}

const SAID_HERE = {
  canceled: "The sign-in was canceled.",
  refused: "The server refused the sign-in.",
  failed: "The sign-in didn't work.",
};

// MCP-specific OAuth callback route.
//
// Unlike the generic oauth_callback which relies on window.opener.postMessage,
// this route uses BroadcastChannel as the PRIMARY communication method.
// This is critical because cross-origin OAuth flows (e.g. Sentry → localhost)
// often lose window.opener due to COOP (Cross-Origin-Opener-Policy) headers.
//
// BroadcastChannel works across all same-origin tabs/popups regardless of opener.
export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const code = searchParams.get("code");
  const state = searchParams.get("state");
  const iss = searchParams.get("iss");
  const error = searchParams.get("error");
  const errorDescription = searchParams.get("error_description");
  if (isNativeState(state)) {
    return redirectToNativeApp({ state, code, iss, error, errorDescription });
  }

  const success = Boolean(code && state);
  const message = success
    ? { success: true, code, state, iss }
    : {
        success: false,
        // Echo back `state` when present so the opener's state-keyed listener
        // routes the failure to its flow instead of waiting for the timeout.
        ...(state ? { state } : {}),
        reason: callbackFailureOf(error),
      };

  return new NextResponse(
    `<!DOCTYPE html>
<html>
  <head><title>MCP Sign-in</title></head>
  <body style="font-family: system-ui, -apple-system, sans-serif; display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; background: #f9fafb;">
    <div style="text-align: center; max-width: 400px; padding: 2rem;">
      <div id="spinner" style="margin: 0 auto 1rem; width: 32px; height: 32px; border: 3px solid #e5e7eb; border-top-color: #3b82f6; border-radius: 50%; animation: spin 0.8s linear infinite;"></div>
      <p id="status" role="status" aria-live="polite" style="color: #374151; font-size: 16px;">Completing sign-in...</p>
    </div>
    <style>@keyframes spin { to { transform: rotate(360deg); } }</style>
    <script>
      (function() {
        var msg = ${safeJsonStringify(message)};
        var payload = { message_type: "mcp_oauth_result", success: msg.success, code: msg.code, state: msg.state, iss: msg.iss, reason: msg.reason };
        var sent = false;

        // Method 1: BroadcastChannel (reliable across tabs/popups, no opener needed)
        try {
          var bc = new BroadcastChannel("oauth_popup");
          bc.postMessage(payload);
          bc.close();
          sent = true;
        } catch(e) { /* BroadcastChannel not supported */ }

        // Method 2: window.opener.postMessage (fallback for same-origin popups)
        try {
          if (window.opener && !window.opener.closed) {
            window.opener.postMessage(payload, window.location.origin);
            sent = true;
          }
        } catch(e) { /* opener not available (COOP) */ }

        // Method 3: localStorage (most reliable cross-tab fallback).
        // Key is scoped by state token so concurrent OAuth flows don't race
        // for a single shared slot (poller destructively reads its own key).
        try {
          if (msg.state) {
            localStorage.setItem("oauth_popup_result_" + msg.state, JSON.stringify(payload));
            sent = true;
          }
        } catch(e) { /* localStorage not available */ }

        var statusEl = document.getElementById("status");
        var spinnerEl = document.getElementById("spinner");
        spinnerEl.style.display = "none";

        if (msg.success && sent) {
          statusEl.textContent = "Sign-in complete! This window will close.";
          statusEl.style.color = "#059669";
          setTimeout(function() { window.close(); }, 1500);
        } else if (msg.success) {
          statusEl.textContent = "Sign-in successful! You can close this tab and return to the builder.";
          statusEl.style.color = "#059669";
        } else {
          statusEl.textContent = ${safeJsonStringify(SAID_HERE)}[msg.reason] + " You can close this window.";
          statusEl.style.color = "#dc2626";
        }
      })();
    </script>
  </body>
</html>`,
    { headers: { "Content-Type": "text/html" } },
  );
}

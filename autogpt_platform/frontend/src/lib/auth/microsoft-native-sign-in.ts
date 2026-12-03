import { createHash } from "node:crypto";
import type { GenericEndpointContext } from "@better-auth/core";
import { verifyProviderIdToken } from "@better-auth/core/oauth2";
import { microsoft } from "@better-auth/core/social-providers";
import { decodeJwt } from "jose";
import { isNativeRequest } from "./native-session-bearer";

type MicrosoftOptions = Parameters<typeof microsoft>[0];

/**
 * "Continue with Microsoft" in the installed app. The app runs Microsoft's
 * sign-in page itself (PKCE, the same Microsoft client as the web) and sends
 * the ID token it gets to /sign-in/social. A browser still signs in only
 * through the redirect, which keeps the tokens of a sign-in that connects
 * Microsoft 365 (sign-in-connection.ts).
 *
 * The app asks Microsoft to sign the SHA-256 of a random nonce into the token
 * and sends the nonce itself here, so a token alone signs no one in: not one
 * a web sign-in stored, and not one copied from the phone.
 *
 * Everything else is the redirect's own path: the same profile mapping
 * (microsoftProfileToUser), sign-up policy (microsoft-sign-up-policy.ts) and
 * emailed-code rule, which the app can't finish and so is refused
 * (require-sign-in-code.ts).
 */
export function nativeMicrosoftIdToken(options: MicrosoftOptions) {
  const verifier = microsoft({
    ...options,
    disableIdTokenSignIn: false,
    verifyIdToken: undefined,
  });
  return {
    disableIdTokenSignIn: false,
    async verifyIdToken(
      token: string,
      nonce?: string,
      ctx?: GenericEndpointContext,
    ) {
      if (!isNativeRequest(ctx?.request?.headers ?? ctx?.headers)) {
        return false;
      }
      if (!nonce) return false;
      // Signature, audience (the Microsoft client), age and tenant binding.
      if (!(await verifyProviderIdToken(verifier, token, undefined, ctx))) {
        return false;
      }
      return decodeJwt(token).nonce === sha256Hex(nonce);
    },
  };
}

function sha256Hex(value: string) {
  return createHash("sha256").update(value).digest("hex");
}

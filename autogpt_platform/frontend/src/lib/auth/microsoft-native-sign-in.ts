import { createHash } from "node:crypto";
import type { GenericEndpointContext } from "@better-auth/core";
import { verifyProviderIdToken } from "@better-auth/core/oauth2";
import { microsoft } from "@better-auth/core/social-providers";
import { decodeJwt } from "jose";
import { isNativeRequest } from "./native-session-bearer";

type MicrosoftOptions = Parameters<typeof microsoft>[0];

/**
 * "Continue with Microsoft" in the installed app. The app runs Microsoft's
 * sign-in page itself with a Microsoft client of its own, a public one (PKCE,
 * no secret), and sends the ID token it gets to /sign-in/social. A browser
 * still signs in only through the redirect, which keeps the tokens of a
 * sign-in that connects Microsoft 365 (sign-in-connection.ts).
 *
 * The app's client is never the web's: the web's is also the backend's
 * connections client, and a public redirect on it would let anyone swap its
 * codes without the secret, for mail and files the person already allowed.
 * So the only audience taken here is AUTH_MICROSOFT_NATIVE_CLIENT_ID; without
 * it, ID tokens stay off.
 *
 * The app asks Microsoft to sign the SHA-256 of a random nonce into the token
 * and sends the nonce itself here, so a token alone signs no one in.
 *
 * Everything else is the redirect's own path: the same profile mapping
 * (microsoftProfileToUser, so the app's client needs the xms_edov claim too),
 * sign-up policy (microsoft-sign-up-policy.ts) and emailed-code rule, which
 * the app can't finish and so is refused (require-sign-in-code.ts).
 */
export function nativeMicrosoftIdToken(options: MicrosoftOptions) {
  const clientId = process.env.AUTH_MICROSOFT_NATIVE_CLIENT_ID;
  if (!clientId) return {};
  const verifier = microsoft({
    ...options,
    clientId,
    clientSecret: undefined,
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
      // Signature, audience (the app's client), age and tenant binding.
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

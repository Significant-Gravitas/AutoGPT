import { signJWT } from "better-auth/plugins/jwt";
import { SIGNING_KEY_OPTIONS } from "./signing-keys";

export const SERVICE_TOKEN_AUDIENCE = "autogpt-platform-backend";
export const FRONTEND_SERVICE_SUBJECT = "service:frontend";

type SignJWTContext = Parameters<typeof signJWT>[0];

/**
 * Mints a short-lived JWT proving "this request came from our frontend" for
 * backend endpoints that run before any user session exists (e.g. auth
 * emails). Signed with the same Better Auth JWKS key the backend already
 * trusts for user tokens (JWT_JWKS_URL), but with a distinct audience and
 * subject so user and service tokens can never stand in for each other.
 * `claims` carries facts the frontend vouches for; it cannot override the
 * subject, audience, scope or lifetime.
 */
export async function mintServiceToken(
  scope: string,
  claims: Record<string, string> = {},
) {
  // Dynamic import: auth.ts (via email.ts) imports this module, so a static
  // import back to ./auth would create an init cycle.
  const { auth } = await import("./auth");
  const context = await auth.$context;
  const nowSeconds = Math.floor(Date.now() / 1000);

  // signJWT only ever dereferences ctx.context; the `as unknown` is required
  // because its declared type demands request-scoped fields (request, body,
  // headers) that don't exist before a session does.
  return signJWT({ context } as unknown as SignJWTContext, {
    // The jwt plugin's own key options (auth.ts), so a service token signs
    // with the key user tokens sign with, even on a fresh install where it
    // is the first token and makes that key.
    options: SIGNING_KEY_OPTIONS,
    payload: {
      ...claims,
      sub: FRONTEND_SERVICE_SUBJECT,
      aud: SERVICE_TOKEN_AUDIENCE,
      scope,
      iat: nowSeconds,
      exp: nowSeconds + 60,
    },
  });
}

// @vitest-environment node
import { createHash } from "node:crypto";
import { exportJWK, generateKeyPair, SignJWT, type JWTPayload } from "jose";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  authRequest,
  getAppleTestState,
  loadAppleAuth,
  nativeHeaders,
  origin,
  prepareAppleAuth,
  type AuthHandler,
} from "./apple-auth-fixture";

// The installed app's "Continue with Microsoft": an ID token from Microsoft's
// own sign-in page, run through the real auth options and Better Auth handler
// (the Apple fixture's in-memory database and mocks).

const state = getAppleTestState();
const webClientID = "microsoft-client-id";
const clientID = "microsoft-app-client-id";
const PERSONAL_TENANT = "9188040d-6c67-4c5b-b112-36a304b66dad";
const JWKS_URL = "https://login.microsoftonline.com/common/discovery/v2.0/keys";
const nonce = "app-generated-microsoft-nonce";
const hashedNonce = createHash("sha256").update(nonce).digest("hex");

let microsoftKey: CryptoKey;

beforeEach(async () => {
  await prepareAppleAuth();
  vi.stubEnv("AUTH_MICROSOFT_CLIENT_ID", webClientID);
  vi.stubEnv("AUTH_MICROSOFT_NATIVE_CLIENT_ID", clientID);
  vi.stubEnv("AUTH_MICROSOFT_CLIENT_SECRET", "microsoft-client-secret"); // pragma: allowlist secret
  const keys = await generateKeyPair("RS256");
  microsoftKey = keys.privateKey;
  const jwk = await exportJWK(keys.publicKey);
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = input instanceof Request ? input.url : String(input);
      if (url === JWKS_URL) {
        return Response.json({
          keys: [{ ...jwk, kid: "microsoft-test-key", alg: "RS256" }],
        });
      }
      throw new Error(`Unexpected external request: ${url}`);
    }),
  );
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

function microsoftIdentity(claims: JWTPayload = {}) {
  const now = Math.floor(Date.now() / 1000);
  const tid = typeof claims.tid === "string" ? claims.tid : PERSONAL_TENANT;
  return new SignJWT({
    iss: `https://login.microsoftonline.com/${tid}/v2.0`,
    aud: clientID,
    sub: "microsoft-subject",
    oid: "00000000-0000-0000-0000-00000000abcd",
    tid,
    iat: now,
    exp: now + 300,
    email: "sam@outlook.com",
    name: "Sam Outlook",
    nonce: hashedNonce,
    ...claims,
  })
    .setProtectedHeader({ alg: "RS256", kid: "microsoft-test-key" })
    .sign(microsoftKey);
}

async function signInMicrosoft(
  handler: AuthHandler,
  claims: JWTPayload = {},
  options: { nonce?: string | null; headers?: Record<string, string> } = {},
) {
  return handler(
    authRequest(
      "sign-in/social",
      {
        provider: "microsoft",
        idToken: {
          token: await microsoftIdentity(claims),
          nonce: options.nonce === null ? undefined : (options.nonce ?? nonce),
        },
      },
      options.headers ?? nativeHeaders,
    ),
  );
}

describe("native Continue with Microsoft", () => {
  it("signs an Outlook.com account in and hands the app its session", async () => {
    const response = await signInMicrosoft(await loadAppleAuth());

    expect(response.status).toBe(200);
    expect(response.headers.get("set-auth-token")).toContain(".");
    const { user } = await response.json();
    expect(user).toMatchObject({
      email: "sam@outlook.com",
      emailVerified: true,
      name: "Sam Outlook",
    });
    expect(state.database.UserAuthAccount).toEqual([
      expect.objectContaining({
        providerId: "microsoft",
        accountId: "00000000-0000-0000-0000-00000000abcd",
      }),
    ]);
  });

  it.each<{ name: string; headers: Record<string, string> }>([
    { name: "a browser", headers: { Origin: origin } },
    { name: "no app marker", headers: {} },
  ])("refuses an ID token from $name", async ({ headers }) => {
    const response = await signInMicrosoft(
      await loadAppleAuth(),
      {},
      {
        headers,
      },
    );

    expect(response.headers.get("set-auth-token")).toBeNull();
    expect(response.status).toBeGreaterThanOrEqual(400);
    expect(state.database.UserAuthSession).toHaveLength(0);
  });

  it.each([
    { name: "no nonce", claims: {}, nonce: null },
    { name: "another sign-in's nonce", claims: {}, nonce: "other-nonce" },
    // A token alone, its claim sent back as the nonce.
    { name: "the token's own claim", claims: {}, nonce: hashedNonce },
    { name: "a plain nonce claim", claims: { nonce }, nonce },
    { name: "another client", claims: { aud: "someone-else" } },
    // The web's client is confidential; the app's path never takes it.
    { name: "the web's client", claims: { aud: webClientID } },
    { name: "a mismatched tenant", claims: { iss: "https://evil.test/v2.0" } },
    { name: "an expired token", claims: { exp: 1 } },
  ])("refuses $name", async ({ claims, nonce: sent }) => {
    const response = await signInMicrosoft(await loadAppleAuth(), claims, {
      nonce: sent,
    });

    expect(response.status).toBe(401);
    expect(response.headers.get("set-auth-token")).toBeNull();
    expect(state.database.UserAuthIdentity).toHaveLength(0);
  });

  it("refuses every ID token until the app has a client of its own", async () => {
    vi.stubEnv("AUTH_MICROSOFT_NATIVE_CLIENT_ID", "");
    const response = await signInMicrosoft(await loadAppleAuth());

    expect(response.status).toBe(404);
    expect(response.headers.get("set-auth-token")).toBeNull();
    expect(state.database.UserAuthSession).toHaveLength(0);
  });

  it("creates no account for an address Microsoft didn't confirm", async () => {
    const response = await signInMicrosoft(await loadAppleAuth(), {
      email: "sam@example.com",
    });

    expect(response.status).toBe(403);
    expect((await response.json()).code).toBe("account_not_linked");
    expect(state.database.UserAuthIdentity).toHaveLength(0);
  });

  it("signs up no AutoGPT team address through Microsoft", async () => {
    const response = await signInMicrosoft(await loadAppleAuth(), {
      tid: "11111111-1111-1111-1111-111111111111",
      email: "sam@agpt.co",
      xms_edov: true,
    });

    expect(response.status).toBe(403);
    expect((await response.json()).code).toBe("team_email_requires_google");
    expect(state.database.UserAuthIdentity).toHaveLength(0);
  });
});

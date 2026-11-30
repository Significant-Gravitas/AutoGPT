import { APIError } from "better-auth/api";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const getServerAuthTokenMock = vi.fn();
const signOutMock = vi.fn();
const { cookieJar, setCalls } = vi.hoisted(() => ({
  cookieJar: new Map<string, string>(),
  setCalls: [] as Array<{
    name: string;
    value: string;
    options?: { maxAge?: number; secure?: boolean; path?: string };
  }>,
}));

vi.mock("../auth", () => ({
  auth: {
    api: {
      signOut: (...args: unknown[]) => signOutMock(...args),
    },
  },
}));

vi.mock("@/lib/auth/server/getServerAuthToken", () => ({
  readServerAuthToken: () => getServerAuthTokenMock(),
}));

vi.mock("next/headers", () => ({
  headers: vi.fn(async () => new Headers()),
  cookies: async () => ({
    getAll: () =>
      [...cookieJar.keys()].map((name) => ({
        name,
        value: cookieJar.get(name) ?? "",
      })),
    set: (
      name: string,
      value: string,
      options?: { maxAge?: number; secure?: boolean; path?: string },
    ) => {
      setCalls.push({ name, value, options });
      if (options?.maxAge === 0) cookieJar.delete(name);
      else cookieJar.set(name, value);
    },
    delete: (name: string) => {
      cookieJar.delete(name);
    },
  }),
}));

const captureExceptionMock = vi.hoisted(() => vi.fn());

vi.mock("@sentry/nextjs", () => ({
  withServerActionInstrumentation: (
    _name: string,
    _options: object,
    fn: () => unknown,
  ) => fn(),
  captureException: captureExceptionMock,
}));

import { getWebSocketToken, serverLogout } from "../actions";

beforeEach(() => {
  getServerAuthTokenMock.mockReset();
  signOutMock.mockReset();
  vi.spyOn(console, "error").mockImplementation(() => undefined);
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("getWebSocketToken", () => {
  it("returns the token from the server auth helper", async () => {
    getServerAuthTokenMock.mockResolvedValue("ws-token-123");

    const result = await getWebSocketToken();

    expect(result).toEqual({ token: "ws-token-123" });
  });

  it("keeps token issuance outages retryable", async () => {
    getServerAuthTokenMock.mockRejectedValue(new Error("jwks unreachable"));

    const result = await getWebSocketToken();

    expect(result.token).toBeNull();
    expect(result.error).toBe("jwks unreachable");
    expect(result.retryable).toBe(true);
  });

  it.each([
    ["UNAUTHORIZED", false],
    ["FORBIDDEN", false],
    ["TOO_MANY_REQUESTS", true],
    ["INTERNAL_SERVER_ERROR", true],
  ] as const)(
    "classifies token issuance rejection %s",
    async (status, retryable) => {
      getServerAuthTokenMock.mockRejectedValue(new APIError(status));

      expect(await getWebSocketToken()).toMatchObject({
        token: null,
        retryable,
      });
    },
  );
});

describe("serverLogout", () => {
  beforeEach(() => {
    cookieJar.clear();
    setCalls.length = 0;
  });

  it("signs out via Better Auth and clears the auth cookies", async () => {
    signOutMock.mockResolvedValue({ success: true });
    cookieJar.set("better-auth.session_token", "tok");
    cookieJar.set("better-auth.session_data", "data");
    cookieJar.set("sb-localhost-auth-token", "legacy");
    cookieJar.set("theme", "dark");

    const result = await serverLogout();

    expect(signOutMock).toHaveBeenCalledWith({
      headers: expect.any(Headers),
    });
    expect(result).toEqual({ success: true });
    // All auth cookies (Better Auth + leftover Supabase) are expired;
    // unrelated cookies survive.
    expect(cookieJar.has("better-auth.session_token")).toBe(false);
    expect(cookieJar.has("better-auth.session_data")).toBe(false);
    expect(cookieJar.has("sb-localhost-auth-token")).toBe(false);
    expect(cookieJar.has("theme")).toBe(true);
  });

  it("still clears the cookies and reports success when sign-out throws", async () => {
    // A failed server-side revocation must not leave a half-dead session
    // whose surviving cookie bounces the user back into the app.
    const revocationError = new Error("session revocation failed");
    signOutMock.mockRejectedValue(revocationError);
    cookieJar.set("better-auth.session_token", "tok");

    const result = await serverLogout();

    expect(result).toEqual({ success: true });
    expect(cookieJar.has("better-auth.session_token")).toBe(false);
    // The user is logged out locally, but the session row may still be live —
    // that's only actionable if it's reported, not just console.error'd.
    expect(captureExceptionMock).toHaveBeenCalledWith(revocationError);
  });

  it("expires the admin impersonation cookie so it can't outlive the session", async () => {
    signOutMock.mockResolvedValue({ success: true });
    cookieJar.set("better-auth.session_token", "tok");
    cookieJar.set("admin-impersonate-user-id", "impersonated-user");

    await serverLogout();

    expect(cookieJar.has("admin-impersonate-user-id")).toBe(false);
    const expiry = setCalls.find((c) => c.name === "admin-impersonate-user-id");
    expect(expiry?.options?.maxAge).toBe(0);
    expect(expiry?.options?.path).toBe("/");
    // Set client-side with Secure (lib/impersonation.ts); match it.
    expect(expiry?.options?.secure).toBe(true);
  });

  it("expires __Secure- cookies WITH the Secure attribute so HTTPS logout isn't rejected", async () => {
    // Regression: a bare cookies().delete() emits Set-Cookie without `Secure`,
    // which the browser rejects for `__Secure-`-prefixed cookies over HTTPS —
    // the session survives and /login bounces the user straight back in. The
    // deletion must carry Secure + maxAge 0 for the prefixed cookies.
    signOutMock.mockResolvedValue({ success: true });
    cookieJar.set("__Secure-better-auth.session_token", "tok");
    cookieJar.set("__Secure-better-auth.session_data", "data");
    cookieJar.set("better-auth.session_token", "plain");

    await serverLogout();

    expect(cookieJar.has("__Secure-better-auth.session_token")).toBe(false);
    expect(cookieJar.has("__Secure-better-auth.session_data")).toBe(false);

    const secureExpiry = setCalls.find(
      (c) => c.name === "__Secure-better-auth.session_token",
    );
    expect(secureExpiry?.options?.maxAge).toBe(0);
    expect(secureExpiry?.options?.secure).toBe(true);

    // A non-prefixed cookie (local HTTP) is expired without requiring Secure.
    const plainExpiry = setCalls.find(
      (c) => c.name === "better-auth.session_token",
    );
    expect(plainExpiry?.options?.maxAge).toBe(0);
    expect(plainExpiry?.options?.secure).toBe(false);
  });
});

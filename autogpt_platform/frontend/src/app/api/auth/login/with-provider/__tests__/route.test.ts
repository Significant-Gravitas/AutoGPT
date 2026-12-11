import { APIError } from "better-auth/api";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { server } from "@/mocks/mock-server";

const signInSocialMock = vi.fn();
const isWaitlistErrorMock = vi.fn();
const logWaitlistErrorMock = vi.fn();

vi.mock("@/lib/auth/auth", () => ({
  auth: {
    api: {
      signInSocial: (...args: unknown[]) => signInSocialMock(...args),
    },
  },
}));

vi.mock("@/app/api/auth/utils", () => ({
  isWaitlistError: (...args: unknown[]) => isWaitlistErrorMock(...args),
  logWaitlistError: (...args: unknown[]) => logWaitlistErrorMock(...args),
}));

import { POST } from "../route";

function makeProviderRequest(body: unknown): Request {
  return new Request("http://localhost:3000/api/auth/login/with-provider", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}

// Sign-in uses these clients, and the backend says its connections use
// `connections`.
function signInClients(
  connections: Record<string, string | null> = {
    google: "google-client",
    microsoft: "microsoft-client",
  },
) {
  vi.stubEnv("AUTH_GOOGLE_CLIENT_ID", "google-client");
  vi.stubEnv("AUTH_MICROSOFT_CLIENT_ID", "microsoft-client");
  server.use(
    http.get("*/api/internal/auth/sign-in-connection", () =>
      HttpResponse.json(connections),
    ),
  );
}

beforeEach(() => {
  signInSocialMock.mockReset();
  isWaitlistErrorMock.mockReset().mockReturnValue(false);
  logWaitlistErrorMock.mockReset();
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("POST /api/auth/login/with-provider", () => {
  it("returns the social sign-in URL and comes back to the callback with the page's next", async () => {
    signInSocialMock.mockResolvedValue({
      url: "https://accounts.google.com/o/oauth2/auth?state=xyz",
    });

    const request = makeProviderRequest({
      provider: "google",
      redirectTo: "/auth/callback?next=/marketplace",
    });
    const response = await POST(request);

    expect(signInSocialMock).toHaveBeenCalledWith({
      body: {
        provider: "google",
        callbackURL: "/auth/callback?next=%2Fmarketplace",
        errorCallbackURL: "/login?next=%2Fmarketplace",
      },
      headers: request.headers,
    });
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      url: "https://accounts.google.com/o/oauth2/auth?state=xyz",
      connecting: false,
    });
  });

  it("asks Google for the data scopes too when its sign-in can connect", async () => {
    signInClients();
    signInSocialMock.mockResolvedValue({
      url: "https://accounts.google.com/x",
    });
    const { GOOGLE_ACCESS_SCOPES } = await import("@/lib/google-access");

    const response = await POST(
      makeProviderRequest({
        provider: "google",
        redirectTo: "/auth/callback?next=/marketplace",
      }),
    );

    const [{ body }] = signInSocialMock.mock.calls[0];
    expect(body.scopes).toEqual(GOOGLE_ACCESS_SCOPES);
    // A refused sign-in says it was connecting, so /login can offer one
    // without connecting.
    expect(body.errorCallbackURL).toBe(
      "/login?connect=google&next=%2Fmarketplace",
    );
    expect(await response.json()).toMatchObject({ connecting: true });
  });

  it("signs in without the data scopes when asked to", async () => {
    signInClients();
    signInSocialMock.mockResolvedValue({
      url: "https://accounts.google.com/x",
    });

    const response = await POST(
      makeProviderRequest({ provider: "google", connect: false }),
    );

    const [{ body }] = signInSocialMock.mock.calls[0];
    expect(body.scopes).toBeUndefined();
    expect(body.errorCallbackURL).not.toContain("connect=");
    expect(await response.json()).toMatchObject({ connecting: false });
  });

  it("only signs in where sign-in has a client of its own", async () => {
    signInClients();
    // Not the client the backend's Google connections use.
    vi.stubEnv("AUTH_GOOGLE_CLIENT_ID", "login-client");
    signInSocialMock.mockResolvedValue({
      url: "https://accounts.google.com/x",
    });

    const response = await POST(makeProviderRequest({ provider: "google" }));

    const [{ body }] = signInSocialMock.mock.calls[0];
    expect(body.scopes).toBeUndefined();
    expect(body.errorCallbackURL).not.toContain("connect=");
    expect(await response.json()).toMatchObject({ connecting: false });
  });

  it("asks a provider whose data isn't connected at sign-in for nothing more", async () => {
    signInClients();
    signInSocialMock.mockResolvedValue({ url: "https://github.com/oauth" });

    await POST(makeProviderRequest({ provider: "github" }));

    const [{ body }] = signInSocialMock.mock.calls[0];
    expect(body.scopes).toBeUndefined();
  });

  it("falls back to the default callback URL when redirectTo is omitted", async () => {
    vi.stubEnv("AUTH_CALLBACK_URL", "");
    signInSocialMock.mockResolvedValue({ url: "https://github.com/oauth" });

    await POST(makeProviderRequest({ provider: "github" }));

    expect(signInSocialMock).toHaveBeenCalledWith({
      body: {
        provider: "github",
        callbackURL: "/auth/callback",
        errorCallbackURL: "/login",
      },
      headers: expect.any(Headers),
    });
  });

  it("sends a refused sign-in, such as a banned account, back to /login", async () => {
    signInSocialMock.mockResolvedValue({ url: "https://discord.com/oauth2" });

    await POST(makeProviderRequest({ provider: "discord" }));

    expect(signInSocialMock.mock.calls[0][0].body.errorCallbackURL).toBe(
      "/login",
    );
  });

  it("tells /login that a refused sign-in was Microsoft's", async () => {
    signInSocialMock.mockResolvedValue({ url: "https://login.example/x" });

    await POST(makeProviderRequest({ provider: "microsoft" }));

    expect(signInSocialMock).toHaveBeenCalledWith({
      body: expect.objectContaining({
        provider: "microsoft",
        errorCallbackURL: "/login?provider=microsoft",
      }),
      headers: expect.any(Headers),
    });
  });

  it("keeps the deep link when it sends a refused Microsoft sign-in to /login", async () => {
    signInSocialMock.mockResolvedValue({ url: "https://login.example/x" });

    await POST(
      makeProviderRequest({
        provider: "microsoft",
        redirectTo:
          "http://localhost:3000/auth/callback?provider=microsoft&next=%2Flink%2Fabc",
      }),
    );

    expect(signInSocialMock).toHaveBeenCalledWith({
      body: expect.objectContaining({
        errorCallbackURL: "/login?provider=microsoft&next=%2Flink%2Fabc",
      }),
      headers: expect.any(Headers),
    });
  });

  it("leaves out a next that would go off the site", async () => {
    signInSocialMock.mockResolvedValue({ url: "https://login.example/x" });

    await POST(
      makeProviderRequest({
        provider: "microsoft",
        redirectTo:
          "http://localhost:3000/auth/callback?provider=microsoft&next=https%3A%2F%2Fevil.example",
      }),
    );

    expect(signInSocialMock).toHaveBeenCalledWith({
      body: expect.objectContaining({
        errorCallbackURL: "/login?provider=microsoft",
      }),
      headers: expect.any(Headers),
    });
  });

  // The login and signup pages send their own address with the callback's.
  // Better Auth is given a path: where its callback sends the browser can
  // then only be this site.
  it("hands Better Auth the callback as a path of this site, with the whole page to return to", async () => {
    const authorize =
      "/auth/authorize?response_type=code&client_id=autogpt-local-executor&redirect_uri=http%3A%2F%2Flocalhost%3A41899%2Fcallback&scope=CONNECT_LOCAL_EXECUTOR&code_challenge=E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM&code_challenge_method=S256&state=af0ifjsldkj";
    signInSocialMock.mockResolvedValue({ url: "https://login.example/x" });

    await POST(
      makeProviderRequest({
        provider: "microsoft",
        redirectTo: `https://dev-builder.agpt.co/auth/callback?provider=microsoft&next=${encodeURIComponent(authorize)}`,
      }),
    );

    const [{ body }] = signInSocialMock.mock.calls[0];
    const callback = new URL(body.callbackURL, "https://site.example");
    expect(body.callbackURL.startsWith("/auth/callback?")).toBe(true);
    expect([...callback.searchParams.keys()]).toEqual(["provider", "next"]);
    expect(callback.searchParams.get("provider")).toBe("microsoft");
    expect(callback.searchParams.get("next")).toBe(authorize);
    const refused = new URL(body.errorCallbackURL, "https://site.example");
    expect(refused.pathname).toBe("/login");
    expect(refused.searchParams.get("next")).toBe(authorize);
  });

  it.each([
    ["another site", "https://evil.example/auth/callback"],
    ["a host-only address", "//evil.example/auth/callback"],
    ["a backslash host", "/\\evil.example/auth/callback"],
    ["this site's name as a login", "https://app.example@evil.example/"],
    ["a script", "javascript:alert(document.domain)"],
    ["another page of this site", "/logout"],
    ["an API route of this site", "/api/auth/sign-out"],
    ["a next on another site", "/auth/callback?next=https://evil.example"],
    ["a host-only next", "/auth/callback?next=//evil.example"],
    ["a backslash next", "/auth/callback?next=/%5Cevil.example"],
    ["a dot-segment next", "/auth/callback?next=/.//evil.example"],
    [
      "an email sign-up's markers",
      "/auth/callback?method=email&marketing_opt_out=1",
    ],
    ["a number", 41899],
    ["a list", ["https://evil.example"]],
    ["an empty string", ""],
  ])(
    "comes back to the plain callback when told to return to %s",
    async (_label, redirectTo) => {
      vi.stubEnv("AUTH_CALLBACK_URL", "");
      signInSocialMock.mockResolvedValue({ url: "https://github.com/oauth" });

      const response = await POST(
        makeProviderRequest({ provider: "github", redirectTo }),
      );

      expect(response.status).toBe(200);
      expect(signInSocialMock).toHaveBeenCalledWith({
        body: {
          provider: "github",
          callbackURL: "/auth/callback",
          errorCallbackURL: "/login",
        },
        headers: expect.any(Headers),
      });
    },
  );

  it("keeps a safe next out of an address that names another site", async () => {
    signInSocialMock.mockResolvedValue({ url: "https://github.com/oauth" });

    await POST(
      makeProviderRequest({
        provider: "github",
        redirectTo: "https://evil.example/anywhere?next=/library",
      }),
    );

    expect(signInSocialMock.mock.calls[0][0].body).toEqual({
      provider: "github",
      callbackURL: "/auth/callback?next=%2Flibrary",
      errorCallbackURL: "/login?next=%2Flibrary",
    });
  });

  it("starts Apple browser login through the existing provider endpoint", async () => {
    vi.stubEnv("AUTH_CALLBACK_URL", "");
    const url = "https://appleid.apple.com/auth/authorize?state=apple-state";
    signInSocialMock.mockResolvedValue({ url });
    const request = makeProviderRequest({ provider: "apple" });
    const response = await POST(request);
    expect(signInSocialMock).toHaveBeenCalledWith({
      body: {
        provider: "apple",
        callbackURL: "/auth/callback",
        errorCallbackURL: "/login",
      },
      headers: request.headers,
    });
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ url, connecting: false });
  });

  it("returns 400 when no provider is supplied", async () => {
    const response = await POST(makeProviderRequest({ redirectTo: "/x" }));

    expect(response.status).toBe(400);
    expect(await response.json()).toEqual({ error: "Invalid provider" });
    expect(signInSocialMock).not.toHaveBeenCalled();
  });

  it("returns 403 not_allowed for waitlist rejections", async () => {
    isWaitlistErrorMock.mockReturnValue(true);
    signInSocialMock.mockRejectedValue(
      new APIError("BAD_REQUEST", {
        message: 'The email address "[email]" is not allowed to register.',
        code: "P0001",
      }),
    );

    const response = await POST(makeProviderRequest({ provider: "google" }));

    expect(response.status).toBe(403);
    expect(await response.json()).toEqual({ error: "not_allowed" });
    expect(logWaitlistErrorMock).toHaveBeenCalledWith(
      "OAuth Provider",
      expect.any(String),
    );
  });

  it("matches the waitlist gate on the body message, not the status-shaped error.message", async () => {
    isWaitlistErrorMock.mockReturnValue(true);
    const gateError = new APIError("FORBIDDEN", {
      message: "Signups are not allowed.",
    });
    // At runtime auth.api surfaces the status as error.message while the
    // gate's reason lives in body.message; model that split so this test
    // fails if the route ever matches on error.message again.
    Object.defineProperty(gateError, "message", { value: "FORBIDDEN" });
    signInSocialMock.mockRejectedValue(gateError);

    const response = await POST(makeProviderRequest({ provider: "google" }));

    expect(response.status).toBe(403);
    expect(isWaitlistErrorMock).toHaveBeenCalledWith(
      undefined,
      "Signups are not allowed.",
    );
  });

  it("returns 400 with the Better Auth message for other APIErrors", async () => {
    signInSocialMock.mockRejectedValue(
      new APIError("BAD_REQUEST", {
        message: "Provider not configured",
        code: "PROVIDER_NOT_FOUND",
      }),
    );

    const response = await POST(makeProviderRequest({ provider: "discord" }));

    expect(response.status).toBe(400);
    expect(await response.json()).toEqual({ error: "Provider not configured" });
  });

  it("returns 500 when sign-in fails with an unexpected error", async () => {
    signInSocialMock.mockRejectedValue(new Error("connection refused"));

    const response = await POST(makeProviderRequest({ provider: "google" }));

    expect(response.status).toBe(500);
    expect(await response.json()).toEqual({
      error: "Failed to initiate OAuth",
    });
  });

  it("returns 400 when the request body is not valid JSON", async () => {
    const request = new Request(
      "http://localhost:3000/api/auth/login/with-provider",
      {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: "{not json",
      },
    );

    const response = await POST(request);

    expect(response.status).toBe(400);
    expect(await response.json()).toEqual({
      error: "Invalid JSON body",
    });
  });
});

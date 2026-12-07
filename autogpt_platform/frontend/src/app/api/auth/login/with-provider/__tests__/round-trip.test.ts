// @vitest-environment node
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { server } from "@/mocks/mock-server";
import { sanitizeAuthNext } from "@/lib/auth-redirect";
import { providerCallbackPath } from "@/lib/auth/provider-callback";

// Where a browser ends after "Continue with Google" or "Continue with
// Microsoft": this route, the real Better Auth handler with the app's own
// options (on an in-memory database), the provider's callback, then
// /auth/callback. The provider's token endpoint and the backend are answered
// here. In node rather than happy-dom, whose Request drops the state cookie
// the callback checks.

vi.mock("pg", () => ({
  Pool: class {
    async query(sql: string) {
      if (sql.includes("is_auth_access_blocked(")) {
        return { rowCount: 1, rows: [{ blocked: false }] };
      }
      if (sql.includes("record_auth_ip_event(")) {
        return { rowCount: 1, rows: [] };
      }
      throw new Error(`unexpected query: ${sql}`);
    }
  },
}));
const testDB = vi.hoisted(() => ({ current: {} as Record<string, unknown[]> }));
// The cookies Better Auth sets while the route starts a sign-in. In the app
// its Next plugin writes them to the response.
const browser = vi.hoisted(() => ({ cookies: [] as string[] }));
vi.mock("better-auth", async (importOriginal) => {
  const actual = await importOriginal<typeof import("better-auth")>();
  const { memoryAdapter } = await import("better-auth/adapters/memory");
  return {
    ...actual,
    betterAuth: (options: Parameters<typeof actual.betterAuth>[0]) =>
      actual.betterAuth({
        ...options,
        database: memoryAdapter(testDB.current),
        plugins: options.plugins?.filter(
          (plugin) => plugin.id === "admin" || plugin.id === "next-cookies",
        ),
      }),
  };
});
vi.mock("better-auth/next-js", async () => {
  const { createAuthMiddleware } = await import("better-auth/api");
  return {
    nextCookies: () => ({
      id: "next-cookies",
      hooks: {
        after: [
          {
            matcher: () => true,
            handler: createAuthMiddleware(async (ctx) => {
              const headers = ctx.context.responseHeaders;
              if (headers instanceof Headers) {
                browser.cookies.push(...headers.getSetCookie());
              }
            }),
          },
        ],
      },
    }),
  };
});
vi.mock("next/server", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/server")>()),
  after: vi.fn(),
}));
vi.mock("next/cache", () => ({ revalidatePath: vi.fn() }));
vi.mock("@/lib/auth/supabase-bridge", () => ({
  supabaseBridge: vi.fn(() => ({ id: "supabase-bridge" })),
}));
vi.mock("@/lib/auth/email-mirror", () => ({
  mirrorVerifiedEmailToPlatformUser: vi.fn(),
}));
vi.mock("@/lib/auth/provision-platform-user", () => ({
  provisionPlatformUser: vi.fn(async () => "created"),
  platformUserExists: vi.fn(async () => true),
}));
vi.mock("@/lib/auth/email", () => ({ sendAuthEmail: vi.fn() }));
vi.mock("@/lib/auth/service-token", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/service-token")>()),
  mintServiceToken: vi.fn(async () => "service-token"),
}));

// /auth/callback's own lookups: who is signed in, the platform user, and
// whether onboarding is still to do.
const signedIn = vi.hoisted(() => ({
  user: null as { id: string } | null,
  shouldShowOnboarding: false,
}));
vi.mock("@/lib/auth/server/getServerSession", () => ({
  getServerSession: async () =>
    signedIn.user ? { user: signedIn.user } : null,
}));
vi.mock("@/lib/auth/server/rollbackSession", () => ({
  rollbackSession: vi.fn(),
}));
vi.mock("@/app/api/__generated__/endpoints/auth/auth", () => ({
  postV1GetOrCreateUser: async () => ({
    status: 200,
    data: {},
    headers: new Headers({ "X-AutoGPT-User-Created": "false" }),
  }),
  postV1RecordUserConsent: async () => ({ status: 200 }),
}));
vi.mock("@/app/api/helpers", () => ({
  getOnboardingStatus: async () => ({
    shouldShowOnboarding: signedIn.shouldShowOnboarding,
  }),
}));

const SITE = "http://localhost:3000";
const PERSONAL_TENANT = "9188040d-6c67-4c5b-b112-36a304b66dad";
// What a program setting up a computer opens. `state` and `code_challenge`
// are checked by that program when the browser comes back to it.
const AUTHORIZE =
  "/auth/authorize?response_type=code&client_id=autogpt-local-executor&redirect_uri=http%3A%2F%2Flocalhost%3A41899%2Fcallback&scope=CONNECT_LOCAL_EXECUTOR&code_challenge=E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM&code_challenge_method=S256&state=af0ifjsldkj";

type Provider = "google" | "microsoft";
type Handler = (request: Request) => Promise<Response>;

beforeEach(() => {
  browser.cookies = [];
  signedIn.user = null;
  signedIn.shouldShowOnboarding = false;
  vi.spyOn(console, "error").mockImplementation(() => undefined);
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

async function startApp() {
  vi.stubEnv("AUTH_REQUIRE_EMAIL_VERIFICATION", "false");
  vi.stubEnv("BETTER_AUTH_URL", SITE);
  vi.stubEnv("BETTER_AUTH_SECRET", "test-secret-that-is-at-least-32-chars");
  vi.stubEnv("AUTH_GOOGLE_CLIENT_ID", "google-client-id");
  vi.stubEnv("AUTH_GOOGLE_CLIENT_SECRET", "google-client-secret"); // pragma: allowlist secret
  vi.stubEnv("AUTH_MICROSOFT_CLIENT_ID", "microsoft-client-id");
  vi.stubEnv("AUTH_MICROSOFT_CLIENT_SECRET", "microsoft-client-secret"); // pragma: allowlist secret
  server.use(
    // Sign-in has clients of its own here, so it asks for no data scopes.
    http.get("*/api/internal/auth/sign-in-connection", () =>
      HttpResponse.json({ google: null, microsoft: null }),
    ),
    http.post("*/api/internal/auth/email/ban-record", () =>
      HttpResponse.json({ banned: false }),
    ),
    http.post("https://oauth2.googleapis.com/token", () =>
      HttpResponse.json({
        token_type: "Bearer",
        access_token: "google-access",
        expires_in: 3599,
        scope: "openid https://www.googleapis.com/auth/userinfo.email",
        id_token: unsignedJWT({
          sub: "google-account-id",
          email: "pat@gmail.com",
          email_verified: true,
          name: "Pat",
        }),
      }),
    ),
    http.post(
      "https://login.microsoftonline.com/common/oauth2/v2.0/token",
      () =>
        HttpResponse.json({
          token_type: "Bearer",
          access_token: "microsoft-access",
          expires_in: 3600,
          scope: "openid profile email",
          id_token: unsignedJWT({
            sub: "pairwise",
            oid: "personal-id",
            tid: PERSONAL_TENANT,
            email: "pat@outlook.com",
            name: "Pat",
          }),
        }),
    ),
  );
  vi.doUnmock("@/lib/auth/auth");
  vi.resetModules();
  testDB.current = {
    UserAuthIdentity: [],
    UserAuthSession: [],
    UserAuthAccount: [],
    UserAuthVerification: [],
  };
  const { auth } = await import("@/lib/auth/auth");
  const { POST: startSignIn } = await import("../route");
  const { GET: landAfterSignIn } = await import(
    "@/app/(platform)/auth/callback/route"
  );
  return {
    betterAuth: auth.handler as Handler,
    startSignIn,
    landAfterSignIn,
  };
}

function unsignedJWT(claims: Record<string, unknown>) {
  const encode = (part: object) =>
    Buffer.from(JSON.stringify(part)).toString("base64url");
  return `${encode({ alg: "none" })}.${encode(claims)}.`;
}

// The address the browser is at after following `location` from `from`.
function follow(location: string | null, from: string) {
  if (location === null) throw new Error(`no redirect from ${from}`);
  return new URL(location, from).href;
}

interface Journey {
  provider: Provider;
  // What the login or signup page asks the route to come back to.
  redirectTo: unknown;
}

// The browser's whole trip: the page's request to this route, the provider
// (which answers with a code), Better Auth's callback, then wherever that
// sends it. Returns each address the browser was sent to.
async function signIn({ provider, redirectTo }: Journey) {
  const app = await startApp();
  const started = await app.startSignIn(
    new Request(`${SITE}/api/auth/login/with-provider`, {
      method: "POST",
      headers: { "content-type": "application/json", origin: SITE },
      body: JSON.stringify({ provider, redirectTo }),
    }),
  );
  expect(started.status).toBe(200);
  const { url } = (await started.json()) as { url: string };
  const state = new URL(url).searchParams.get("state") ?? "";
  const cookie = browser.cookies
    .map((header) => header.split(";")[0])
    .join("; ");

  const providerCallback = `${SITE}/api/auth/callback/${provider}?code=provider-code&state=${state}`;
  const back = await app.betterAuth(
    new Request(providerCallback, { headers: { cookie } }),
  );
  const afterProvider = follow(back.headers.get("location"), providerCallback);
  expect(testDB.current.UserAuthSession).toHaveLength(1);

  // Only this site's own callback page is run on; another site's is where
  // the trip would have ended.
  if (new URL(afterProvider).origin !== SITE) {
    return { afterProvider, end: afterProvider };
  }
  signedIn.user = { id: "user-1" };
  const landed = await app.landAfterSignIn(new Request(afterProvider));
  return {
    afterProvider,
    end: follow(landed.headers.get("location"), afterProvider),
  };
}

// As the login and signup pages build it from their own `?next=`.
function fromPage(provider: Provider, next: string | null) {
  return `${SITE}${providerCallbackPath(provider, sanitizeAuthNext(next))}`;
}

describe("Signing in with a provider from a page that needed sign-in", () => {
  it.each(["google", "microsoft"] as const)(
    "ends at the approval address it started from, unchanged (%s)",
    async (provider) => {
      const { end } = await signIn({
        provider,
        redirectTo: fromPage(provider, AUTHORIZE),
      });

      expect(end).toBe(`${SITE}${AUTHORIZE}`);
    },
  );

  it("ends there for an account that still has onboarding to do", async () => {
    signedIn.shouldShowOnboarding = true;

    const { end } = await signIn({
      provider: "google",
      redirectTo: fromPage("google", AUTHORIZE),
    });

    expect(end).toBe(`${SITE}${AUTHORIZE}`);
  });

  it("ends at Home when the page named nowhere to return to", async () => {
    const { end } = await signIn({
      provider: "google",
      redirectTo: fromPage("google", null),
    });

    expect(end).toBe(`${SITE}/copilot`);
  });
});

// A request to this route can be sent by any page, so what it is told to
// come back to is not to be believed. Better Auth sends the browser there
// after the provider without checking it, because the route calls it
// in-process.
describe("A sign-in told to come back somewhere else", () => {
  const elsewhere = [
    ["another site", "https://evil.example/auth/callback"],
    ["a host-only address", "//evil.example/auth/callback"],
    ["a backslash host", "/\\evil.example/auth/callback"],
    ["this site's name as a login", `${SITE}@evil.example/auth/callback`],
    ["this site's name as a prefix", `${SITE}.evil.example/auth/callback`],
    ["a script", "javascript:alert(document.domain)"],
    ["a data address", "data:text/html,<script>alert(1)</script>"],
    ["a number", 41899],
    ["a list", ["https://evil.example"]],
  ] as const;

  it.each(elsewhere)(
    "stays on this site and ends at Home: %s",
    async (_label, redirectTo) => {
      const { afterProvider, end } = await signIn({
        provider: "google",
        redirectTo,
      });

      expect(new URL(afterProvider).origin).toBe(SITE);
      expect(new URL(afterProvider).pathname).toBe("/auth/callback");
      expect(end).toBe(`${SITE}/copilot`);
    },
  );

  it("keeps the page of this site that an address on another site names", async () => {
    const { afterProvider, end } = await signIn({
      provider: "google",
      redirectTo: "https://evil.example/auth/callback?next=/library",
    });

    expect(afterProvider).toBe(`${SITE}/auth/callback?next=%2Flibrary`);
    expect(end).toBe(`${SITE}/library`);
  });

  const elsewhereByNext = [
    ["another site", "https://evil.example/"],
    ["a host-only address", "//evil.example/"],
    ["a backslash host", "/\\evil.example"],
    ["a tab before the host", "/\t/evil.example"],
    ["a dot segment before the host", "/.//evil.example"],
    ["an encoded dot segment", "/%2e//evil.example"],
    ["a parent segment before the host", "/x/..//evil.example"],
  ] as const;

  it.each(elsewhereByNext)(
    "ends at Home when the page it names is %s",
    async (_label, next) => {
      const { afterProvider, end } = await signIn({
        provider: "google",
        redirectTo: `${SITE}/auth/callback?next=${encodeURIComponent(next)}`,
      });

      expect(new URL(afterProvider).origin).toBe(SITE);
      expect(end).toBe(`${SITE}/copilot`);
    },
  );

  // Signed in, then straight out again, or counted as a different kind of
  // sign-up: a page of this site other than the callback is no better.
  it.each([
    ["the sign-out page", "/logout"],
    ["an API route", "/api/auth/sign-out"],
    [
      "the callback, dressed as an email sign-up that refuses marketing",
      "/auth/callback?method=email&marketing_opt_out=1",
    ],
  ])("comes back to the plain callback, not %s", async (_label, redirectTo) => {
    const { afterProvider } = await signIn({ provider: "google", redirectTo });

    expect(afterProvider).toBe(`${SITE}/auth/callback`);
  });
});

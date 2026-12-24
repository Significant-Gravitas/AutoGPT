import { describe, expect, test } from "vitest";
import {
  getAuthDeepLink,
  isDefaultLanding,
  sanitizeAuthNext,
  withAuthTracking,
} from "./auth-redirect";

describe("sanitizeAuthNext", () => {
  test("returns null when the param is missing or empty", () => {
    expect(sanitizeAuthNext(null)).toBeNull();
    expect(sanitizeAuthNext(undefined)).toBeNull();
    expect(sanitizeAuthNext("")).toBeNull();
  });

  test("rejects absolute URLs and other off-site redirects", () => {
    expect(sanitizeAuthNext("https://phishing.site")).toBeNull();
    expect(sanitizeAuthNext("http://example.com/path")).toBeNull();
    expect(sanitizeAuthNext("javascript:alert(1)")).toBeNull();
    expect(sanitizeAuthNext("mailto:victim@example.com")).toBeNull();
  });

  test("rejects protocol-relative paths so `//evil.com` cannot redirect off-site", () => {
    expect(sanitizeAuthNext("//evil.com")).toBeNull();
    expect(sanitizeAuthNext("//evil.com/foo")).toBeNull();
  });

  test("rejects paths that do not start with /", () => {
    expect(sanitizeAuthNext("library")).toBeNull();
    expect(sanitizeAuthNext("..\\evil")).toBeNull();
  });

  test("accepts same-origin relative paths verbatim", () => {
    expect(sanitizeAuthNext("/library")).toBe("/library");
    expect(sanitizeAuthNext("/onboarding?step=2")).toBe("/onboarding?step=2");
    expect(sanitizeAuthNext("/library#section")).toBe("/library#section");
    expect(sanitizeAuthNext("/")).toBe("/");
  });

  // /copilot is only a server redirect to /home, and a client navigation into it
  // from a (no-navbar) page crashes the App Router with React #310.
  test.each([
    ["/copilot", "/home"],
    ["/copilot/", "/home"],
    ["/copilot?sessionId=abc", "/home?sessionId=abc"],
    ["/copilot#frag", "/home#frag"],
    ["/copilot/?sessionId=abc#frag", "/home?sessionId=abc#frag"],
  ])("maps %s to %s so the redirect hop is skipped", (value, expected) => {
    expect(sanitizeAuthNext(value)).toBe(expected);
  });

  test.each([
    "/copilots",
    "/copilot/styleguide",
    "/home",
    "/home?sessionId=abc",
  ])("leaves %s untouched", (value) => {
    expect(sanitizeAuthNext(value)).toBe(value);
  });

  // Everything below resolves off-origin through the WHATWG URL parser, which
  // is what window.location.href and NextResponse.redirect both use. Each case
  // passes a naive startsWith("/") && !startsWith("//") check, so they are the
  // family of bypasses that guard cannot see.
  describe("off-origin escapes that survive a prefix-only check", () => {
    const escapes = [
      ["backslash host", "/\\evil.com"],
      ["backslash host with path", "/\\evil.com/path"],
      ["double backslash", "\\\\evil.com"],
      ["mixed slash/backslash", "/\\/evil.com"],
      ["backslash after slash", "/\\\\evil.com"],
      ["tab before host", "/\t/evil.com"],
      ["newline before host", "/\n/evil.com"],
      ["carriage return before host", "/\r/evil.com"],
      ["backslash anywhere in path", "/foo\\bar"],
    ] as const;

    test.each(escapes)("rejects %s", (_label, value) => {
      expect(sanitizeAuthNext(value)).toBeNull();
    });

    test("the rejected values really do resolve off-origin", () => {
      // Guards the premise: if a future URL-parser change made these safe, this
      // assertion fails and tells us the guard can be relaxed, rather than the
      // tests silently over-protecting.
      const origin = "https://app.example";
      const offOrigin = escapes
        .map(([, value]) => value)
        .filter((value) => {
          try {
            return new URL(value, origin).origin !== origin;
          } catch {
            return false;
          }
        });
      expect(offOrigin.length).toBeGreaterThan(0);
    });
  });

  test("percent-encoded backslash is covered (searchParams decodes before we see it)", () => {
    const decoded = new URLSearchParams("next=%2F%5Cevil.com").get("next");
    expect(decoded).toBe("/\\evil.com");
    expect(sanitizeAuthNext(decoded)).toBeNull();
  });

  test("keeps accepting ordinary paths that merely contain unusual characters", () => {
    expect(sanitizeAuthNext("/build?flowID=a-b_c.d~e")).toBe(
      "/build?flowID=a-b_c.d~e",
    );
    expect(sanitizeAuthNext("/search?q=a%20b&x=1")).toBe("/search?q=a%20b&x=1");
    expect(sanitizeAuthNext("/path/with-dash/and_underscore")).toBe(
      "/path/with-dash/and_underscore",
    );
  });
});

// The address a sign-in returns to rides in `next` through /login, the trip to
// Google or Microsoft and /auth/callback. Whatever comes out of the check is
// handed to the browser, so the browser's own URL parser is the judge here.
describe("the address a sign-in returns to stays on this site", () => {
  const SITE = "https://app.example";

  // What the browser makes of the address on a page of this site, and then of
  // that page's own path read as an address again: routers keep the parsed
  // path and navigate to it, and a parsed path can begin with "//". An
  // address that can't be parsed goes nowhere, which isn't this site either.
  function staysOnThisSite(address: string) {
    try {
      const first = new URL(address, `${SITE}/login`);
      if (first.origin !== SITE) return false;
      const reread = new URL(
        first.pathname + first.search + first.hash,
        `${SITE}/login`,
      );
      return reread.origin === SITE;
    } catch {
      return false;
    }
  }

  const AUTHORIZE =
    "/auth/authorize?response_type=code&client_id=autogpt-local-executor&redirect_uri=http%3A%2F%2Flocalhost%3A41899%2Fcallback&scope=CONNECT_LOCAL_EXECUTOR&code_challenge=E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM&code_challenge_method=S256&state=af0ifjsldkj";

  test("an OAuth approval address comes back unchanged, query and all", () => {
    const fromLoginPage = new URLSearchParams(
      `next=${encodeURIComponent(AUTHORIZE)}`,
    ).get("next");

    expect(sanitizeAuthNext(fromLoginPage)).toBe(AUTHORIZE);
    expect(getAuthDeepLink(fromLoginPage)).toBe(AUTHORIZE);
  });

  // Dot segments go when the address is parsed, which leaves a path that
  // begins with "//": another site's address.
  test.each([
    "/.//evil.example",
    "/././/evil.example",
    "/..//evil.example",
    "/x/..//evil.example",
    "/%2e//evil.example",
    "/%2E%2e//evil.example",
    "/.%2E//evil.example/home?utm_source=x",
  ])("rejects %s, whose path parses to another site's address", (value) => {
    expect(staysOnThisSite(value)).toBe(false);
    expect(sanitizeAuthNext(value)).toBeNull();
    expect(getAuthDeepLink(value)).toBeNull();
  });

  test.each([
    "/library/./agents",
    "/library/../home?sessionId=abc",
    "/x//y",
    "/search?q=//evil.example",
    "/search#//evil.example",
    "/auth/authorize?redirect_uri=https%3A%2F%2Fapp.partner.example%2Fcb",
  ])("keeps %s, which stays on this site", (value) => {
    expect(staysOnThisSite(value)).toBe(true);
    expect(sanitizeAuthNext(value)).toBe(value);
  });

  const STARTS = [
    "",
    "/",
    "//",
    "///",
    "/\\",
    "\\\\",
    "\\/",
    "/\\/",
    "/\t/",
    "/\n/",
    "\t//",
    " //",
    " /",
    "/ /",
    "/./",
    "/.//",
    "/..//",
    "/x/..//",
    "/%2e//",
    "/%2E%2E//",
    "/;//",
    "/?//",
    "/#//",
    "/@",
    "/.@",
    "@",
    "/%2f%2f",
    "/%5c",
    "/\u0000/",
    "/\u2028/",
    "/\u00a0/",
    "\uff0f\uff0f",
    "/\uff0f",
    "https://",
    "HTTPS://",
    "http://",
    "https:/",
    "https:",
    "https:\\\\",
    "/https://",
    "javascript:",
    "data:text/html,",
    "ftp://",
  ];
  const HOSTS = [
    "evil.example",
    "app.example@evil.example",
    "evil.example:443",
  ];
  const ENDS = ["", "/", "/home", "?next=/home", "#/home", "/..", "/%2e%2e//"];
  const attempts = STARTS.flatMap((start) =>
    HOSTS.flatMap((host) => ENDS.map((end) => `${start}${host}${end}`)),
  );

  test("nothing the check lets through leaves this site", () => {
    const leaves = attempts.filter((attempt) => {
      const allowed = sanitizeAuthNext(attempt);
      return allowed !== null && !staysOnThisSite(allowed);
    });

    expect(leaves).toEqual([]);
  });

  test("the attempts do include addresses the browser reads as another site", () => {
    const leaving = attempts.filter((attempt) => !staysOnThisSite(attempt));

    // Without these the test above would prove nothing.
    expect(leaving.length).toBeGreaterThan(200);
    expect(leaving).toContain("/.//evil.example");
    expect(leaving).toContain("/\\evil.example");
    expect(leaving).toContain("//evil.example/home");
  });

  test("what it lets through is a path: no scheme and no host", () => {
    const allowed = attempts
      .map((attempt) => sanitizeAuthNext(attempt))
      .filter((value): value is string => value !== null);

    expect(allowed.length).toBeGreaterThan(0);
    for (const value of allowed) {
      expect(value.startsWith("/")).toBe(true);
      expect(value.startsWith("//")).toBe(false);
      expect(value).not.toContain("\\");
    }
  });
});

// `/login?next=/home` is where every signed-out visit to the app root lands.
// Such a `next` names no page the user chose, so it must not send someone who
// hasn't finished onboarding to Home.
describe("isDefaultLanding", () => {
  test.each([
    "/",
    "/home",
    "/home/",
    "/home?",
    "/home#",
    "/?ref=newsletter",
    "/#top",
    "/home?utm_source=newsletter&utm_campaign=launch",
    "/home?gclid=abc",
    "/home?fbclid=abc&ref=x",
  ])("%s is a default landing", (value) => {
    expect(isDefaultLanding(value)).toBe(true);
  });

  test.each([
    "/home?sessionId=abc",
    "/home?sessionId=abc&utm_source=newsletter",
    "/home?autosubmit=true",
    "/home#chat",
    "/homework",
    "/home/settings",
    "/library",
    "/library?utm_source=newsletter",
    "/marketplace/agent/autogpt/some-workflow",
    "/onboarding",
  ])("%s is not", (value) => {
    expect(isDefaultLanding(value)).toBe(false);
  });
});

describe("getAuthDeepLink", () => {
  test.each([
    "/",
    "/home",
    "/home/",
    "/copilot",
    "/copilot/",
    "/copilot?utm_source=newsletter",
    "/home?utm_campaign=launch",
  ])("drops the default landing %s so onboarding decides", (value) => {
    expect(getAuthDeepLink(value)).toBeNull();
  });

  test("drops what sanitizeAuthNext drops", () => {
    expect(getAuthDeepLink(null)).toBeNull();
    expect(getAuthDeepLink("")).toBeNull();
    expect(getAuthDeepLink("https://phishing.site")).toBeNull();
    expect(getAuthDeepLink("//evil.com/home")).toBeNull();
    expect(getAuthDeepLink("/\\evil.com")).toBeNull();
  });

  test.each([
    ["/library", "/library"],
    ["/marketplace/agent/autogpt/x", "/marketplace/agent/autogpt/x"],
    ["/home?sessionId=abc", "/home?sessionId=abc"],
    ["/copilot?sessionId=abc", "/home?sessionId=abc"],
    [
      "/auth/integrations/oauth_callback?code=1",
      "/auth/integrations/oauth_callback?code=1",
    ],
  ])("keeps the real deep link %s", (value, expected) => {
    expect(getAuthDeepLink(value)).toBe(expected);
  });
});

// A campaign or ad visit lands on /login?next=/home?utm_source=…, so the
// page an auth flow sends the user to must carry those params to analytics.
describe("withAuthTracking", () => {
  test.each([
    [
      "/onboarding",
      "/home?utm_source=newsletter",
      "/onboarding?utm_source=newsletter",
    ],
    [
      "/onboarding",
      "/copilot?utm_source=ads&utm_campaign=launch&gclid=abc",
      "/onboarding?utm_source=ads&utm_campaign=launch&gclid=abc",
    ],
    ["/copilot", "/home?_gl=1*abc", "/copilot?_gl=1*abc"],
    ["/onboarding", "/?utm_source=x&step=2", "/onboarding?utm_source=x"],
  ])(
    "adds the tracking params to %s for next=%s",
    (destination, next, expected) => {
      expect(withAuthTracking(destination, next)).toBe(expected);
    },
  );

  test.each([
    ["/onboarding", null],
    ["/onboarding", "/home"],
    ["/onboarding", "/library?utm_source=x"],
    ["/onboarding", "https://evil.example/home?utm_source=x"],
  ])("leaves %s alone for next=%s", (destination, next) => {
    expect(withAuthTracking(destination, next)).toBe(destination);
  });
});

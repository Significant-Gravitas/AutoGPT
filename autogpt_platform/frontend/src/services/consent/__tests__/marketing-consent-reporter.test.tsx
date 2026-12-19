import { IMPERSONATION_COOKIE_NAME } from "@/lib/constants";
import {
  encodeImpersonation,
  setImpersonationViewer,
} from "@/lib/impersonation";
import { server } from "@/mocks/mock-server";
import {
  answerCookiebot,
  configureCookiebot,
  installCookiebot,
  removeCookiebot,
} from "@/tests/integrations/cookiebot";
import {
  clearGlobalPrivacyControl,
  setGlobalPrivacyControl,
} from "@/tests/integrations/global-privacy-control";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MarketingConsentReporter } from "../MarketingConsentReporter";
import { resetMarketingConsentReportForTests } from "../useReportMarketingConsent";

// What a signed-in page tells the backend about the visitor's Cookiebot
// marketing answer (marketing-consent-journey.spec.ts runs the same through
// the whole stack). The request is the boundary: what reaches
// POST /api/auth/user/cookie-consent, and when.

const auth = vi.hoisted(() => ({ user: null as { id: string } | null }));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: auth.user, isUserLoading: false }),
}));

const STORED_ACCEPT = encodeURIComponent(
  "{stamp:'s1',necessary:true,preferences:true,statistics:true,marketing:true,method:'explicit',ver:1,utc:1765000000000,region:'de'}",
);

const DECLINED_AT = 1765000000000;
const SEEN_ASKING_AT = 1766000000000;

/** A `CookieConsent` value as Cookiebot stores it. */
function storedAnswer(stamp: string, marketing: boolean, utc: number) {
  return encodeURIComponent(
    `{stamp:'${stamp}',necessary:true,preferences:false,statistics:true,marketing:${marketing},method:'explicit',ver:1,utc:${utc},region:'de'}`,
  );
}

/** Captures each report's body; the nth answers with statuses[n], or the last. */
function captureReports(...statuses: number[]) {
  const bodies: unknown[] = [];
  server.use(
    http.post("*/api/auth/user/cookie-consent", async ({ request }) => {
      bodies.push(await request.json());
      const status = statuses[bodies.length - 1] ?? statuses.at(-1) ?? 204;
      return new HttpResponse(null, { status });
    }),
  );
  return bodies;
}

function renderPage() {
  const client = new QueryClient({
    defaultOptions: { mutations: { retry: false } },
  });
  function page() {
    return (
      <QueryClientProvider client={client}>
        <MarketingConsentReporter />
      </QueryClientProvider>
    );
  }
  const { rerender } = render(page());
  return { rerender: () => rerender(page()) };
}

function setCookies(value: string) {
  Object.defineProperty(document, "cookie", {
    configurable: true,
    writable: true,
    value,
  });
}

beforeEach(() => {
  window.localStorage.clear();
  auth.user = { id: "user-1" };
  configureCookiebot();
  resetMarketingConsentReportForTests();
});

afterEach(() => {
  vi.useRealTimers();
  clearGlobalPrivacyControl();
  removeCookiebot();
  Reflect.deleteProperty(document, "cookie");
  setImpersonationViewer(null);
  window.sessionStorage.clear();
  vi.unstubAllEnvs();
});

describe("MarketingConsentReporter", () => {
  it("reports Cookiebot's marketing answer once, and again when it changes", async () => {
    const bodies = captureReports();
    installCookiebot({ statistics: true, marketing: true });

    renderPage();
    await waitFor(() => expect(bodies).toHaveLength(1));
    act(() => answerCookiebot({ statistics: true, marketing: true }));
    act(() => answerCookiebot({ statistics: true }));

    await waitFor(() =>
      expect(bodies).toContainEqual({ marketing: false, answered_at: null }),
    );
    expect(bodies).toEqual([
      { marketing: true, answered_at: null },
      { marketing: false, answered_at: null },
    ]);
  });

  it("reports Cookiebot's answer even when a Playwright build forces analytics on", async () => {
    const bodies = captureReports();
    vi.stubEnv("NEXT_PUBLIC_PW_TEST", "true");
    window.localStorage.setItem(
      "autogpt-pw-analytics",
      JSON.stringify({ key: "phc_test", host: "http://analytics.invalid" }),
    );
    installCookiebot({ marketing: true });

    renderPage();

    await waitFor(() =>
      expect(bodies).toEqual([{ marketing: true, answered_at: null }]),
    );
  });

  it("reports when the visitor gave the answer that counts, not a stale copy's later time", async () => {
    const bodies = captureReports();
    // A host-only copy left beside a domain-wide one: the decline counts.
    setCookies(
      `CookieConsent=${storedAnswer("s1", false, DECLINED_AT)}; CookieConsent=${storedAnswer("s2", true, DECLINED_AT + 86_400_000)}`,
    );
    installCookiebot({ statistics: true });

    renderPage();

    await waitFor(() =>
      expect(bodies).toEqual([
        { marketing: false, answered_at: new Date(DECLINED_AT).toISOString() },
      ]),
    );
  });

  it("reports false while Cookiebot asks again over a stored accept, as of when the page first saw it ask, however often it is sent", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(SEEN_ASKING_AT);
    const bodies = captureReports(503, 204);
    document.cookie = `CookieConsent=${STORED_ACCEPT}; path=/`;
    installCookiebot();

    renderPage();
    await waitFor(() => expect(bodies).toHaveLength(1));
    vi.setSystemTime(SEEN_ASKING_AT + 60_000);
    // Sent again once the failed report is settled, as the banner shows.
    await waitFor(() => {
      window.dispatchEvent(new Event("CookiebotOnDialogDisplay"));
      expect(bodies).toHaveLength(2);
    });

    const asOfFirstSeen = {
      marketing: false,
      answered_at: new Date(SEEN_ASKING_AT).toISOString(),
    };
    expect(bodies).toEqual([asOfFirstSeen, asOfFirstSeen]);
  });

  it("dates that decline from when the page first saw Cookiebot ask, even before the user loaded", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(SEEN_ASKING_AT);
    const bodies = captureReports();
    auth.user = null;
    document.cookie = `CookieConsent=${STORED_ACCEPT}; path=/`;

    const page = renderPage();
    installCookiebot();
    act(() => {
      window.dispatchEvent(new Event("CookiebotOnDialogDisplay"));
    });
    vi.setSystemTime(SEEN_ASKING_AT + 60_000);
    auth.user = { id: "user-1" };
    page.rerender();

    await waitFor(() =>
      expect(bodies).toEqual([
        {
          marketing: false,
          answered_at: new Date(SEEN_ASKING_AT).toISOString(),
        },
      ]),
    );
  });

  it("reports nothing while the visitor hasn't answered", async () => {
    const bodies = captureReports();
    installCookiebot();

    renderPage();
    act(() => answerCookiebot({ marketing: true }));

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies).toEqual([{ marketing: true, answered_at: null }]);
  });

  it("reports nothing while an admin acts as someone else", async () => {
    const bodies = captureReports();
    auth.user = { id: "admin-1" };
    setImpersonationViewer({ id: "admin-1", role: "admin" });
    setCookies(
      `${IMPERSONATION_COOKIE_NAME}=${encodeURIComponent(
        encodeImpersonation({ target: "user-1", owner: "admin-1" }),
      )}`,
    );
    installCookiebot({ marketing: true });

    renderPage();
    act(() => answerCookiebot({ marketing: true }));
    // The admin stops acting as them; the next answer is their own.
    setImpersonationViewer(null);
    act(() => answerCookiebot({ statistics: true }));

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies).toEqual([{ marketing: false, answered_at: null }]);
  });

  it("reports nothing without a Cookiebot domain group", async () => {
    const bodies = captureReports();
    vi.stubEnv("NEXT_PUBLIC_COOKIEBOT_CBID", "");
    // A CookieConsent cookie something else left on the host.
    document.cookie = `CookieConsent=${STORED_ACCEPT}; path=/`;
    installCookiebot({ marketing: true });

    renderPage();
    act(() => answerCookiebot({ marketing: true }));
    // Only once there is one does an answer count.
    configureCookiebot();
    act(() => answerCookiebot({ statistics: true }));

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies).toEqual([{ marketing: false, answered_at: null }]);
  });

  it("sends a report the backend failed again with the next answer", async () => {
    const bodies = captureReports(404);
    installCookiebot({ marketing: true });

    renderPage();
    await waitFor(() => expect(bodies).toHaveLength(1));
    act(() => answerCookiebot({ marketing: true }));

    await waitFor(() => expect(bodies).toHaveLength(2));
  });
});

describe("MarketingConsentReporter with Global Privacy Control", () => {
  it("reports a decline over Cookiebot's accept, and keeps reporting it however the visitor answers", async () => {
    const bodies = captureReports();
    setGlobalPrivacyControl(true);
    installCookiebot({ statistics: true, marketing: true });

    renderPage();
    await waitFor(() => expect(bodies).toHaveLength(1));
    act(() => answerCookiebot({ statistics: true, marketing: true }));
    act(() => answerCookiebot({ statistics: true }));

    expect(bodies).toEqual([{ marketing: false, answered_at: null }]);
  });

  it("reports a decline for a visitor Cookiebot doesn't ask, whose implied answer allows everything", async () => {
    const bodies = captureReports();
    setGlobalPrivacyControl(true);
    setCookies("CookieConsent=-1");
    installCookiebot({
      preferences: true,
      statistics: true,
      marketing: true,
    });

    renderPage();

    await waitFor(() =>
      expect(bodies).toEqual([{ marketing: false, answered_at: null }]),
    );
  });

  it("reports a decline before the visitor has answered", async () => {
    const bodies = captureReports();
    setGlobalPrivacyControl(true);
    installCookiebot();

    renderPage();

    await waitFor(() =>
      expect(bodies).toEqual([{ marketing: false, answered_at: null }]),
    );
  });

  it("reports Cookiebot's own answer when the browser's setting is off", async () => {
    const bodies = captureReports();
    setGlobalPrivacyControl(false);
    setCookies("CookieConsent=-1");
    installCookiebot({ statistics: true, marketing: true });

    renderPage();

    await waitFor(() =>
      expect(bodies).toEqual([{ marketing: true, answered_at: null }]),
    );
  });

  it("reports nothing while an admin acts as someone else", async () => {
    const bodies = captureReports();
    setGlobalPrivacyControl(true);
    auth.user = { id: "admin-1" };
    setImpersonationViewer({ id: "admin-1", role: "admin" });
    setCookies(
      `${IMPERSONATION_COOKIE_NAME}=${encodeURIComponent(
        encodeImpersonation({ target: "user-1", owner: "admin-1" }),
      )}`,
    );
    installCookiebot({ marketing: true });

    renderPage();
    act(() => answerCookiebot({ marketing: true }));
    await settleRequests();
    expect(bodies).toEqual([]);

    // The admin stops acting as them; the next answer is their own.
    setImpersonationViewer(null);
    act(() => answerCookiebot({ statistics: true, marketing: true }));
    await waitFor(() =>
      expect(bodies).toEqual([{ marketing: false, answered_at: null }]),
    );
  });

  it("reports nothing without a Cookiebot domain group", async () => {
    const bodies = captureReports();
    setGlobalPrivacyControl(true);
    vi.stubEnv("NEXT_PUBLIC_COOKIEBOT_CBID", "");
    installCookiebot({ marketing: true });

    renderPage();
    act(() => answerCookiebot({ marketing: true }));
    await settleRequests();
    expect(bodies).toEqual([]);

    // Only once there is one does the browser's setting count.
    configureCookiebot();
    act(() => answerCookiebot({ statistics: true, marketing: true }));
    await waitFor(() =>
      expect(bodies).toEqual([{ marketing: false, answered_at: null }]),
    );
  });
});

// Long enough for a report the page sent to reach the mocked backend.
async function settleRequests() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 100));
  });
}

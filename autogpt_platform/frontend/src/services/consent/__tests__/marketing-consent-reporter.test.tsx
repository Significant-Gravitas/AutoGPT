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

function captureReports(status = 204) {
  const bodies: unknown[] = [];
  server.use(
    http.post("*/api/auth/user/cookie-consent", async ({ request }) => {
      bodies.push(await request.json());
      return new HttpResponse(null, { status });
    }),
  );
  return bodies;
}

function renderPage() {
  const client = new QueryClient({
    defaultOptions: { mutations: { retry: false } },
  });
  render(
    <QueryClientProvider client={client}>
      <MarketingConsentReporter />
    </QueryClientProvider>,
  );
}

// Long enough for a report the page would send on mount to have gone.
function settle() {
  return new Promise((resolve) => setTimeout(resolve, 50));
}

beforeEach(() => {
  window.localStorage.clear();
  auth.user = { id: "user-1" };
  configureCookiebot();
  resetMarketingConsentReportForTests();
});

afterEach(() => {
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
    await settle();
    act(() => answerCookiebot({ statistics: true }));

    await waitFor(() => expect(bodies).toHaveLength(2));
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

  it("reports false while Cookiebot asks again over a stored accept", async () => {
    const bodies = captureReports();
    document.cookie = `CookieConsent=${STORED_ACCEPT}; path=/`;
    installCookiebot();

    renderPage();

    await waitFor(() =>
      expect(bodies).toEqual([{ marketing: false, answered_at: null }]),
    );
  });

  it("reports nothing while the visitor hasn't answered", async () => {
    const bodies = captureReports();
    installCookiebot();

    renderPage();
    await settle();

    expect(bodies).toEqual([]);
  });

  it("reports nothing while an admin acts as someone else", async () => {
    const bodies = captureReports();
    auth.user = { id: "admin-1" };
    setImpersonationViewer({ id: "admin-1", role: "admin" });
    Object.defineProperty(document, "cookie", {
      configurable: true,
      writable: true,
      value: `${IMPERSONATION_COOKIE_NAME}=${encodeURIComponent(
        encodeImpersonation({ target: "user-1", owner: "admin-1" }),
      )}`,
    });
    installCookiebot({ marketing: true });

    renderPage();
    await settle();

    expect(bodies).toEqual([]);
  });

  it("reports nothing without a Cookiebot domain group", async () => {
    const bodies = captureReports();
    vi.stubEnv("NEXT_PUBLIC_COOKIEBOT_CBID", "");
    installCookiebot({ marketing: true });

    renderPage();
    await settle();

    expect(bodies).toEqual([]);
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

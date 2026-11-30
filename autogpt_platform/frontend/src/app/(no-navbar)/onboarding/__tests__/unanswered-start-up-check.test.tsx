import {
  getGetV1OnboardingStateMockHandler200,
  getGetV1OnboardingStateResponseMock,
  getPatchV1UpdateOnboardingStateMockHandler200,
  getPatchV1UpdateOnboardingStateResponseMock,
} from "@/app/api/__generated__/endpoints/onboarding/onboarding.msw";
import { SESSION_CHECK_DEADLINE_MS } from "@/lib/auth/hooks/session-check-deadline";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { act, render, screen } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import OnboardingPage from "../page";
import { useOnboardingWizardStore } from "../store";

// A new account lands on onboarding and the page's first session check gets
// no answer, the start of the funnel BUILDER-9E1 reports from. The lookup is
// cancelled at its deadline and start-up's fallback goes out at once, so the
// page loads as soon as the server answers that (#17028). While the checks
// were server actions, the fallback waited behind the unanswered lookup and
// the page waited out a second deadline.

vi.mock("@/lib/auth/actions", () => ({
  serverLogout: vi.fn(),
  getWebSocketToken: () => Promise.resolve({ token: null }),
}));
vi.mock("@/services/analytics/reset-identity", () => ({
  resetAnalyticsIdentity: vi.fn(),
}));
vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));
const router = vi.hoisted(() => ({
  replace: vi.fn(),
  push: vi.fn(),
  refresh: vi.fn(),
  prefetch: vi.fn(),
  back: vi.fn(),
  forward: vi.fn(),
}));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => "/onboarding",
}));

const NEW_USER: User = {
  id: "new-user",
  email: "new@example.com",
  user_metadata: {},
};

let neverAnswered = Promise.withResolvers<void>();
let lookups: Request[] = [];
let fallbacks: Request[] = [];

beforeEach(() => {
  neverAnswered = Promise.withResolvers<void>();
  lookups = [];
  fallbacks = [];
  localStorage.clear();
  sessionStorage.clear();
  useOnboardingWizardStore.getState().reset();
  vi.spyOn(console, "warn").mockImplementation(() => undefined);
  server.use(
    http.post("*/api/auth/session/current-user", async ({ request }) => {
      lookups.push(request);
      await neverAnswered.promise;
      return HttpResponse.json({ user: NEW_USER });
    }),
    http.post("*/api/auth/session/validate", ({ request }) => {
      fallbacks.push(request);
      return HttpResponse.json({ user: NEW_USER, isValid: true });
    }),
    getGetV1OnboardingStateMockHandler200(
      getGetV1OnboardingStateResponseMock({
        userId: NEW_USER.id,
        completedSteps: [],
        wizardProgress: null,
        wizardRevision: 0,
      }),
    ),
    getPatchV1UpdateOnboardingStateMockHandler200(() =>
      getPatchV1UpdateOnboardingStateResponseMock({
        userId: NEW_USER.id,
        wizardRevision: 1,
      }),
    ),
  );
});

afterEach(() => {
  neverAnswered.resolve();
  vi.useRealTimers();
  vi.restoreAllMocks();
  useAuthStore.getState().cleanup();
  useAuthStore.setState({
    user: null,
    hasLoadedUser: false,
    isUserLoading: true,
    isValidating: false,
    initializationPromise: null,
    lastValidation: 0,
    routerRef: null,
    apiRef: null,
    currentPath: "",
    sessionEpoch: useAuthStore.getState().sessionEpoch + 1,
  });
});

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

describe("onboarding when its first session check gets no answer", () => {
  test("shows its first step once the fallback answers, one deadline in", async () => {
    // The clock follows real time, as the page's mocked requests need, until
    // the lookup is out; from then on the test steps it itself.
    vi.useFakeTimers({
      toFake: ["setTimeout", "clearTimeout"],
      shouldAdvanceTime: true,
    });
    render(<OnboardingPage />);
    expect(await screen.findByText("Loading your setup…")).toBeDefined();
    await vi.waitFor(() => expect(lookups).toHaveLength(1));
    vi.setTimerTickMode("manual");

    // The deadline was armed as the lookup went out, a moment ago: still
    // waiting, and stepping a whole deadline crosses it wherever it sits.
    expect(fallbacks).toHaveLength(0);
    await advance(SESSION_CHECK_DEADLINE_MS);
    expect(lookups[0].signal.aborted).toBe(true);
    await vi.waitFor(() => expect(fallbacks).toHaveLength(1));

    // findBy gives up after 3 s, well before a second deadline would pass.
    vi.setTimerTickMode("interval");
    expect(await screen.findByTestId("intro-stage")).toBeDefined();
    expect(useAuthStore.getState().user).toEqual(NEW_USER);
  });
});

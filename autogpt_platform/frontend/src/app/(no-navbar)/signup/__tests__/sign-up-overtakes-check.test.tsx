import {
  getGetV1OnboardingStateMockHandler200,
  getGetV1OnboardingStateResponseMock,
  getPatchV1UpdateOnboardingStateMockHandler200,
  getPatchV1UpdateOnboardingStateResponseMock,
} from "@/app/api/__generated__/endpoints/onboarding/onboarding.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import OnboardingPage from "../../onboarding/page";
import { useOnboardingWizardStore } from "../../onboarding/store";
import SignupPage from "../page";

// /signup's start-up check is slow but would answer inside its deadline. The
// sign-up finishes first and the app client-navigates to /onboarding, which
// joins the store's start-up. That late answer was sent before the account
// existed, so it says nobody is signed in: the sign-up cancels it, and the
// store asks for the new session itself. The browser's session cookie is
// faked as `world.session`; every answer is for the cookie its request
// carried when it was sent.

const NEW_USER: User = {
  id: "new-user",
  email: "new@example.com",
  user_metadata: {},
};

const world = vi.hoisted(() => ({
  session: null as null | { id: string; email: string },
}));

const signupAction = vi.hoisted(() => vi.fn());
vi.mock("../actions", () => ({ signup: signupAction }));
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
vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useToast: () => ({ toasts: [], toast: vi.fn(), dismiss: vi.fn() }),
}));
const replace = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", () => ({
  useRouter: () => ({
    replace,
    push: vi.fn(),
    refresh: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
  }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => "/signup",
}));

let slowAnswer = Promise.withResolvers<void>();
// Holds the store's own request for the new session, where a test needs it.
let refreshAnswer = Promise.withResolvers<void>();
let validations: Request[] = [];
let lookups = 0;

beforeEach(() => {
  slowAnswer = Promise.withResolvers<void>();
  refreshAnswer = Promise.withResolvers<void>();
  validations = [];
  lookups = 0;
  world.session = null;
  localStorage.clear();
  sessionStorage.clear();
  useOnboardingWizardStore.getState().reset();
  vi.spyOn(console, "warn").mockImplementation(() => undefined);
  signupAction.mockImplementation(async () => {
    world.session = NEW_USER;
    return { success: true, next: "/onboarding" };
  });
  server.use(
    http.post("*/api/auth/session/current-user", () => {
      lookups += 1;
      return HttpResponse.json({ user: world.session });
    }),
    http.post("*/api/auth/session/validate", async ({ request }) => {
      const sentWith = world.session;
      validations.push(request);
      if (validations.length === 1) await slowAnswer.promise;
      return HttpResponse.json(
        sentWith
          ? { user: sentWith, isValid: true }
          : { user: null, isValid: false },
      );
    }),
    http.post("*/api/auth/session/refresh", () =>
      HttpResponse.json(
        world.session
          ? { user: world.session }
          : { user: null, error: "No active session" },
      ),
    ),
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
  slowAnswer.resolve();
  refreshAnswer.resolve();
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

async function signUpWhileTheStartUpCheckIsOut() {
  render(<SignupPage />);
  // Start-up's lookup answered nobody, and its fallback is still out.
  await waitFor(() => expect(validations).toHaveLength(1));

  fireEvent.change(screen.getByLabelText("Email"), {
    target: { value: NEW_USER.email },
  });
  fireEvent.change(screen.getByLabelText("Password", { selector: "input" }), {
    target: { value: "validpassword123" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Sign up" }));
  await waitFor(() => expect(replace).toHaveBeenCalledWith("/onboarding"));
}

describe("a sign-up that finishes before /signup's own check answers", () => {
  test("onboarding starts from the new account", async () => {
    await signUpWhileTheStartUpCheckIsOut();

    // Cancelled, so the browser drops its answer and any cookies with it.
    expect(validations[0].signal.aborted).toBe(true);
    // The store asked for the new session itself.
    await waitFor(() => expect(useAuthStore.getState().user).toEqual(NEW_USER));

    // The client navigation: onboarding mounts on the same store, and only
    // then does the old check's answer arrive.
    render(<OnboardingPage />);
    slowAnswer.resolve();

    expect(await screen.findByTestId("intro-stage")).toBeDefined();
    expect(useAuthStore.getState().user).toEqual(NEW_USER);
    // Onboarding started from that answer, without a lookup of its own.
    expect(lookups).toBe(1);
  });

  test("onboarding still starts from the new account when the store's request for it gets no answer", async () => {
    // As in a browser, onboarding mounts while that request is still out.
    server.use(
      http.post("*/api/auth/session/refresh", async () => {
        await refreshAnswer.promise;
        return HttpResponse.json(
          { error: "Service Unavailable" },
          { status: 503 },
        );
      }),
    );

    await signUpWhileTheStartUpCheckIsOut();
    expect(validations[0].signal.aborted).toBe(true);

    render(<OnboardingPage />);
    refreshAnswer.resolve();
    slowAnswer.resolve();

    expect(await screen.findByTestId("intro-stage")).toBeDefined();
    expect(useAuthStore.getState().user).toEqual(NEW_USER);
    // Onboarding's own start-up waited for that request, then looked again.
    expect(lookups).toBe(2);
    expect(replace).not.toHaveBeenCalledWith(expect.stringContaining("/login"));
  });

  test("and when onboarding's own lookup gets no answer either, the store's retry finds the new account", async () => {
    const unavailable = () =>
      HttpResponse.json({ error: "Service Unavailable" }, { status: 503 });
    server.use(
      http.post("*/api/auth/session/refresh", async () => {
        await refreshAnswer.promise;
        return unavailable();
      }),
      http.post("*/api/auth/session/current-user", () => {
        lookups += 1;
        // /signup's start-up answers; onboarding's start-up gets nothing.
        return lookups === 1
          ? HttpResponse.json({ user: world.session })
          : unavailable();
      }),
      http.post("*/api/auth/session/validate", async ({ request }) => {
        const sentWith = world.session;
        validations.push(request);
        if (validations.length === 1) await slowAnswer.promise;
        // Onboarding's start-up fallback gets nothing too.
        if (validations.length === 2) return unavailable();
        return HttpResponse.json(
          sentWith
            ? { user: sentWith, isValid: true }
            : { user: null, isValid: false },
        );
      }),
    );

    await signUpWhileTheStartUpCheckIsOut();
    render(<OnboardingPage />);
    refreshAnswer.resolve();
    slowAnswer.resolve();

    // The retry goes out a second after the fallback got no answer.
    expect(
      await screen.findByTestId("intro-stage", {}, { timeout: 5_000 }),
    ).toBeDefined();
    expect(useAuthStore.getState().user).toEqual(NEW_USER);
    expect(validations).toHaveLength(3);
    expect(replace).not.toHaveBeenCalledWith(expect.stringContaining("/login"));
  });
});

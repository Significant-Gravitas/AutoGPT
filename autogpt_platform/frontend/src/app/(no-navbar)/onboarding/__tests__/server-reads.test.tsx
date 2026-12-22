import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { server } from "@/mocks/mock-server";
import { getCurrentUser, validateSession } from "@/lib/auth/actions";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getServerSession } from "@/lib/auth/server/getServerSession";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { FrontendFlag } from "@/app/api/__generated__/models/frontendFlag";
import OnboardingLayout from "../layout";
import OnboardingPage from "../page";
import type { OnboardingPrefill } from "../prefill";
import { readOnboardingPrefill } from "../server/readOnboardingPrefill";
import { writeLocalProgress } from "../progress";
import { useOnboardingWizardStore } from "../store";
import { makeProgress } from "./progress-fixture";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => "/onboarding",
}));
vi.mock("@/lib/auth/actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/actions")>()),
  getCurrentUser: vi.fn(),
  validateSession: vi.fn(),
}));
vi.mock("../server/readOnboardingPrefill", () => ({
  readOnboardingPrefill: vi.fn(),
}));
vi.mock("../steps/IntroStep/IntroStep", () => ({
  IntroStep: ({ slide }: { slide: string }) => (
    <div data-testid={`step-${slide}`} />
  ),
}));
vi.mock("../steps/AccessStep/AccessStep", () => ({
  AccessStep: () => <div data-testid="step-access" />,
}));

const USER_ID = "user-1";
const SESSION = {
  user: {
    id: USER_ID,
    email: "pat@example.com",
    emailVerified: true,
    name: "Pat",
    role: "user",
    createdAt: new Date("2026-01-01T00:00:00Z"),
  },
  session: { id: "session-1", userId: USER_ID },
};

// The wizard's reads, by path: none of them may leave the browser when the
// server has already answered it.
const WIZARD_READS = [
  "/api/feature-flags",
  "/api/platform-config",
  "/api/credits/subscription",
  "/api/onboarding",
  "/api/auth/sign-in-providers",
  "/api/integrations/google/credentials",
  "/api/experiments/assignments/onboarding-interview-experiment",
];

function flags(overrides: Record<string, unknown> = {}) {
  return {
    configured: true,
    flags: {
      [FrontendFlag.ONBOARDING_INTERVIEW]: false,
      [FrontendFlag.ONBOARDING_STEP_ORDER]: [],
      ...overrides,
    },
  };
}

// Each server read is told apart by its time, so every test reads anew.
let readAt = Date.now();

function fullPrefill(overrides: Partial<OnboardingPrefill> = {}) {
  return {
    userID: USER_ID,
    readAt: ++readAt,
    platformConfig: { payment_enabled: true },
    featureFlags: flags(),
    signInProviders: ["credential"],
    subscription: { tier: "NO_TIER" },
    onboardingState: {
      userId: USER_ID,
      completedSteps: [],
      wizardProgress: null,
      wizardRevision: 0,
    },
    ...overrides,
  } as OnboardingPrefill;
}

let browserReads: string[] = [];
function recordRead({ request }: { request: Request }) {
  const path = new URL(request.url).pathname.replace(/^\/api\/proxy/, "");
  if (WIZARD_READS.includes(path)) browserReads.push(path);
}

// The app's query defaults: a fresh answer isn't read again for a minute.
function appQueryClient() {
  return new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60 * 1000 } },
  });
}

async function onboardingPage() {
  return render(await OnboardingLayout({ children: <OnboardingPage /> }), {
    queryClient: appQueryClient(),
  });
}

describe("/onboarding with the server's first-render reads", () => {
  beforeEach(() => {
    useAuthStore.getState().cleanup();
    useAuthStore.setState(useAuthStore.getInitialState(), true);
    useOnboardingWizardStore.getState().reset();
    localStorage.clear();
    sessionStorage.clear();
    browserReads = [];
    server.events.on("request:start", recordRead);
    vi.mocked(getServerSession).mockResolvedValue(
      SESSION as unknown as Awaited<ReturnType<typeof getServerSession>>,
    );
    vi.mocked(getCurrentUser).mockResolvedValue({ user: null });
    vi.mocked(validateSession).mockResolvedValue({
      user: null,
      isValid: true,
    });
    server.use(
      http.get("*/api/feature-flags", () => HttpResponse.json(flags())),
      http.get("*/api/platform-config", () =>
        HttpResponse.json({ payment_enabled: true }),
      ),
      http.get("*/api/credits/subscription", () =>
        HttpResponse.json({ tier: "NO_TIER" }),
      ),
      http.get("*/api/onboarding", () =>
        HttpResponse.json({
          userId: USER_ID,
          completedSteps: [],
          wizardProgress: null,
          wizardRevision: 0,
        }),
      ),
      http.get("*/api/auth/sign-in-providers", () =>
        HttpResponse.json({ providers: ["credential"] }),
      ),
    );
  });

  afterEach(async () => {
    server.events.removeListener("request:start", recordRead);
    await waitFor(() =>
      expect(useAuthStore.getState().isValidating).toBe(false),
    );
    vi.clearAllMocks();
  });

  test("the first step renders without the browser asking for any read the server made", async () => {
    vi.mocked(readOnboardingPrefill).mockResolvedValue(fullPrefill());

    await onboardingPage();

    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(readOnboardingPrefill).toHaveBeenCalledWith(USER_ID);
    expect(browserReads).toEqual([]);
  });

  test("a sign-in that can still connect shows the access step from the server's lookups", async () => {
    vi.mocked(readOnboardingPrefill).mockResolvedValue(
      fullPrefill({
        // With a paywall the access step comes after the plan.
        platformConfig: { payment_enabled: false },
        signInProviders: ["google"],
        signInConnection: { provider: "google", credentials: [] },
      }),
    );

    await onboardingPage();

    expect(await screen.findByTestId("step-access")).toBeDefined();
    expect(browserReads).toEqual([]);
  });

  test("with the interview on, the server's arm lays out the wizard without the browser asking for it", async () => {
    vi.mocked(readOnboardingPrefill).mockResolvedValue(
      fullPrefill({
        featureFlags: flags({ [FrontendFlag.ONBOARDING_INTERVIEW]: true }),
        interviewAssignment: {
          assignment: {
            experiment_key: "onboarding-interview-experiment",
            variant: "interview",
            source: "posthog",
            assigned_at: new Date("2026-01-01T00:00:00Z"),
          },
        },
      }),
    );

    await onboardingPage();

    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(useOnboardingWizardStore.getState().steps.interview).toBeDefined();
    expect(browserReads).toEqual([]);
  });

  test("the browser asks for what the server couldn't read, and only that", async () => {
    const { subscription, onboardingState, ...rest } = fullPrefill();
    void subscription;
    void onboardingState;
    vi.mocked(readOnboardingPrefill).mockResolvedValue(rest);

    await onboardingPage();

    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect([...browserReads].sort()).toEqual([
      "/api/credits/subscription",
      "/api/onboarding",
    ]);
  });

  test("a wizard mounted again from the same server read asks for its progress afresh", async () => {
    const prefill = fullPrefill();
    vi.mocked(readOnboardingPrefill).mockResolvedValue(prefill);
    const first = await onboardingPage();
    expect(await screen.findByTestId("step-team")).toBeDefined();
    first.unmount();
    useOnboardingWizardStore.getState().reset();

    // As a back navigation does with the payload Next kept.
    await onboardingPage();

    expect(await screen.findByTestId("step-team")).toBeDefined();
    await waitFor(() => expect(browserReads).toEqual(["/api/onboarding"]));
  });

  test("a later revision this device saved since the server's read is read afresh", async () => {
    writeLocalProgress(
      USER_ID,
      makeProgress({ currentStep: "team" }),
      false,
      3,
    );
    const prefill = fullPrefill();
    prefill.onboardingState = {
      ...prefill.onboardingState!,
      wizardRevision: 2,
    };
    vi.mocked(readOnboardingPrefill).mockResolvedValue(prefill);

    await onboardingPage();

    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(browserReads).toEqual(["/api/onboarding"]);
  });

  test("the setup placeholder shows until the server's reads answer", async () => {
    let answer!: (prefill: OnboardingPrefill) => void;
    vi.mocked(readOnboardingPrefill).mockReturnValue(
      new Promise((resolve) => {
        answer = resolve;
      }),
    );

    await onboardingPage();

    expect(await screen.findByTestId("onboarding-placeholder")).toBeDefined();
    expect(screen.queryByTestId("step-team")).toBeNull();

    answer(fullPrefill());

    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(browserReads).toEqual([]);
  });

  test("without a server session nothing is read on the server and the browser reads as before", async () => {
    vi.mocked(getServerSession).mockResolvedValue(null);
    vi.mocked(getCurrentUser).mockResolvedValue({
      user: {
        id: USER_ID,
        email: "pat@example.com",
        role: "authenticated",
        user_metadata: { name: "Pat" },
      },
    });

    await onboardingPage();

    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(readOnboardingPrefill).not.toHaveBeenCalled();
    expect(browserReads).toEqual(
      expect.arrayContaining([
        "/api/feature-flags",
        "/api/platform-config",
        "/api/onboarding",
      ]),
    );
  });
});

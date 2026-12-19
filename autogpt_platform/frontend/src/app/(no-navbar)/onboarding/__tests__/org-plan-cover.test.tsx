import {
  getGetSubscriptionStatusMockHandler200,
  getGetSubscriptionStatusResponseMock200,
} from "@/app/api/__generated__/endpoints/credits/credits.msw";
import {
  getGetV1OnboardingStateResponseMock,
  getPatchV1UpdateOnboardingStateResponseMock,
} from "@/app/api/__generated__/endpoints/onboarding/onboarding.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { OnboardingStep } from "@/app/api/__generated__/models/onboardingStep";
import type { OnboardingWizardProgress } from "@/app/api/__generated__/models/onboardingWizardProgress";
import type { UserOnboardingUpdate } from "@/app/api/__generated__/models/userOnboardingUpdate";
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
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import OnboardingPage from "../page";
import { useOnboardingWizardStore } from "../store";
import { landDraftSave, type StoredDraft } from "./draft-save-rule";
import { makeProgress } from "./progress-fixture";

// A company buys a team plan and invites its employees. A brand-new employee
// has no plan of their own (NO_TIER) and payments are on, but the company's
// plan covers them, which the subscription status says: onboarding must never
// ask them to start a trial or subscribe. Without that plan, the same person
// still meets the plan step and its paywall.
//
// The subscription status and the payment setting come over the network
// (MSW); the steps are stand-ins that move the wizard on, as in page.test.tsx.

vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));
const { router, params, user, shownPlanSteps } = vi.hoisted(() => ({
  router: {
    replace: vi.fn(),
    push: vi.fn(),
    refresh: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
  },
  params: new URLSearchParams(),
  user: {
    id: "employee-1",
    email: "pat@example.com",
    user_metadata: { name: "Pat Employee" },
  } as User,
  shownPlanSteps: [] as boolean[],
}));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  useSearchParams: () => params,
  usePathname: () => "/onboarding",
}));
// The hosted product: a local build never asks anyone to pay.
vi.mock("@/services/environment", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: { ...actual.environment, isLocal: () => false },
  };
});
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    isLoggedIn: true,
    isUserLoading: false,
    user,
    refreshSession: () => {},
  }),
}));
function nextStep() {
  useOnboardingWizardStore.getState().nextStep();
}
vi.mock("../steps/IntroStep/IntroStep", () => ({
  IntroStep: ({ slide }: { slide: string }) => (
    <button data-testid={`step-${slide}`} onClick={nextStep}>
      Continue
    </button>
  ),
}));
vi.mock("../steps/RoleStep", () => ({
  RoleStep: () => (
    <button
      data-testid="step-role"
      onClick={() => {
        useOnboardingWizardStore.getState().setRole("Engineering");
        nextStep();
      }}
    >
      Continue
    </button>
  ),
}));
vi.mock("../steps/BrainDumpStep/BrainDumpStep", () => ({
  BrainDumpStep: () => (
    <button data-testid="step-braindump" onClick={nextStep}>
      Continue
    </button>
  ),
}));
// The plan step, with or without its paywall. Stripe would move the wizard on
// from it, so it never does here.
vi.mock("../steps/SubscriptionStep/PlanTrialStep", () => ({
  PlanTrialStep: ({ hasPaywall }: { hasPaywall: boolean }) => {
    shownPlanSteps.push(hasPaywall);
    return (
      <div data-testid="step-subscription" data-paywall={String(hasPaywall)} />
    );
  },
}));
vi.mock("../steps/ConnectToolsStep/ConnectToolsStep", () => ({
  ConnectToolsStep: () => (
    <button data-testid="step-connect-tools" onClick={nextStep}>
      Continue
    </button>
  ),
}));
vi.mock("../steps/PreparingStep", () => ({
  PreparingStep: ({ onComplete }: { onComplete: () => void }) => (
    <button data-testid="step-preparing" onClick={onComplete}>
      Finish
    </button>
  ),
}));

let stored: StoredDraft<OnboardingWizardProgress>;
let completedSteps: OnboardingStep[];

function serveSubscription({ covered }: { covered: boolean }) {
  server.use(
    getGetSubscriptionStatusMockHandler200(
      getGetSubscriptionStatusResponseMock200({
        tier: "NO_TIER",
        covered_by_org_plan: covered,
        pending_tier: null,
        pending_tier_effective_at: null,
        pending_billing_cycle: null,
      }),
    ),
  );
}

// Someone stopped at the plan step before: the steps before it are done.
function stoppedAtThePlanStep() {
  stored.progress = makeProgress({
    currentStep: "subscription",
    completedSteps: ["team", "autopilot", "role", "painPoints"],
  });
}

async function walkToThePlanStepsPlace() {
  for (const step of ["team", "autopilot", "role", "braindump"]) {
    fireEvent.click(await screen.findByTestId(`step-${step}`));
  }
}

beforeEach(() => {
  stored = { progress: null, revision: 0, writerId: null, writeSeq: null };
  completedSteps = [];
  shownPlanSteps.length = 0;
  router.replace.mockClear();
  localStorage.clear();
  sessionStorage.clear();
  useOnboardingWizardStore.getState().reset();
  useAuthStore.setState({ user, hasLoadedUser: true, isUserLoading: false });
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    http.get("*/api/onboarding", () =>
      HttpResponse.json(
        getGetV1OnboardingStateResponseMock({
          userId: user.id,
          completedSteps,
          wizardProgress: stored.progress,
          wizardRevision: stored.revision,
        }),
      ),
    ),
    http.patch("*/api/onboarding", async ({ request }) => {
      const next = landDraftSave(
        stored,
        (await request.json()) as UserOnboardingUpdate,
      );
      if (!next) return HttpResponse.json({ detail: "stale" }, { status: 409 });
      stored = next;
      return HttpResponse.json(
        getPatchV1UpdateOnboardingStateResponseMock({
          userId: user.id,
          completedSteps,
          wizardProgress: stored.progress,
          wizardRevision: stored.revision,
        }),
      );
    }),
    http.post("*/api/onboarding/profile", () => HttpResponse.json({})),
    http.post("*/api/onboarding/step", ({ request }) => {
      const step = new URL(request.url).searchParams.get("step");
      const known = Object.values(OnboardingStep).find((key) => key === step);
      if (known) completedSteps.push(known);
      return HttpResponse.json({});
    }),
  );
});
afterEach(() => {
  useAuthStore.setState({
    user: null,
    hasLoadedUser: false,
    isUserLoading: true,
  });
});

describe("onboarding for someone a team organization's plan covers", () => {
  it("never shows the plan step or its paywall, and finishes onboarding into Home", async () => {
    serveSubscription({ covered: true });
    render(<OnboardingPage />);

    await walkToThePlanStepsPlace();
    fireEvent.click(await screen.findByTestId("step-connect-tools"));
    fireEvent.click(await screen.findByTestId("step-preparing"));

    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    expect(completedSteps).toContain(OnboardingStep.ONBOARDING_COMPLETE);
    expect(shownPlanSteps).toEqual([]);
  });

  it("takes someone who stopped at the paywall before past it, to connecting their tools", async () => {
    stoppedAtThePlanStep();
    serveSubscription({ covered: true });
    render(<OnboardingPage />);

    expect(await screen.findByTestId("step-connect-tools")).toBeDefined();
    expect(shownPlanSteps).toEqual([]);
  });
});

describe("onboarding for the same person without a team plan", () => {
  it("shows the plan step with its paywall after the brain dump, and nothing past it", async () => {
    serveSubscription({ covered: false });
    render(<OnboardingPage />);

    await walkToThePlanStepsPlace();

    const step = await screen.findByTestId("step-subscription");
    expect(step.dataset.paywall).toBe("true");
    expect(screen.queryByTestId("step-connect-tools")).toBeNull();
  });

  it("keeps someone who stopped at the paywall there", async () => {
    stoppedAtThePlanStep();
    serveSubscription({ covered: false });
    render(<OnboardingPage />);

    const step = await screen.findByTestId("step-subscription");
    expect(step.dataset.paywall).toBe("true");
    expect(screen.queryByTestId("step-connect-tools")).toBeNull();
    expect(completedSteps).toEqual([]);
  });

  it("reads a plan status that comes back empty as no plan, and keeps the plan step", async () => {
    server.use(
      http.get(
        "*/api/credits/subscription",
        () => new HttpResponse(null, { status: 204 }),
      ),
    );
    render(<OnboardingPage />);

    await walkToThePlanStepsPlace();

    const step = await screen.findByTestId("step-subscription");
    expect(step.dataset.paywall).toBe("true");
    expect(screen.queryByTestId("step-connect-tools")).toBeNull();
  });
});

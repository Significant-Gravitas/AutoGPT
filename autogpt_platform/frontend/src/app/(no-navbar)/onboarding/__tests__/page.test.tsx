import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import type { User } from "@/lib/auth/types";
import type { OnboardingWizardProgress } from "@/app/api/__generated__/models/onboardingWizardProgress";
import { getGetBrainDumpPlanMockHandler200 } from "@/app/api/__generated__/endpoints/brain-dump/brain-dump.msw";
import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";
import * as Sentry from "@sentry/nextjs";
import {
  installGtagShim,
  removeGtagShim,
} from "@/tests/integrations/gtag-shim";
import { SETUP_LOAD_DEADLINE_MS } from "../components/LoadingSetup/useLoadingSetup";
import OnboardingPage from "../page";
import { useOnboardingWizardStore } from "../store";
import { progressStorageKey } from "../progress";
import { makeProgress as makeBaseProgress } from "./progress-fixture";
import { GOOGLE_ACCESS_SCOPES } from "@/lib/google-access";
import { MICROSOFT_BASE_SCOPES } from "@/lib/microsoft-setup";

// Only the slow-setup report is checked; the rest of Sentry runs as shipped.
vi.mock("@sentry/nextjs", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@sentry/nextjs")>()),
  captureMessage: vi.fn(),
}));
vi.mock("../steps/AccessStep/AccessStep", () => ({
  AccessStep: () => (
    <button
      data-testid="step-access"
      onClick={() => useOnboardingWizardStore.getState().nextStep()}
    >
      Continue
    </button>
  ),
}));
vi.mock("../steps/RoleStep", () => ({
  RoleStep: () => (
    <button
      data-testid="step-role"
      onClick={() => useOnboardingWizardStore.getState().nextStep()}
    >
      Continue
    </button>
  ),
}));
vi.mock("../steps/BrainDumpStep/BrainDumpStep", () => ({
  BrainDumpStep: () => (
    <button
      data-testid="step-braindump"
      onClick={() => useOnboardingWizardStore.getState().nextStep()}
    >
      Continue
    </button>
  ),
}));
vi.mock("../steps/ConnectStep/ConnectStep", () => ({
  ConnectStep: () => <div data-testid="step-connect" />,
}));
vi.mock("../steps/ConnectToolsStep/ConnectToolsStep", () => ({
  ConnectToolsStep: () => (
    <button
      data-testid="step-connect-tools"
      onClick={() => useOnboardingWizardStore.getState().nextStep()}
    >
      Continue
    </button>
  ),
}));
// Stands in for the plan step: Continue moves on only when there is no
// paywall, as the real step does; with one, Stripe moves the wizard, unless
// `planConfirmsInPlace`: the plan is then confirmed without a checkout, and
// the step moves on once the subscription status reports it.
let planConfirmsInPlace = false;
vi.mock("../steps/SubscriptionStep/PlanTrialStep", () => ({
  PlanTrialStep: ({ hasPaywall }: { hasPaywall: boolean }) => (
    <button
      data-testid="step-subscription"
      data-paywall={String(hasPaywall)}
      onClick={() => {
        if (hasPaywall && !planConfirmsInPlace) return;
        if (hasPaywall) tier = "PRO";
        useOnboardingWizardStore.getState().nextStep();
      }}
    >
      Continue
    </button>
  ),
}));
vi.mock("../steps/IntroStep/IntroStep", () => ({
  IntroStep: ({ slide }: { slide: string }) => (
    <button
      data-testid={`step-${slide}`}
      onClick={() => useOnboardingWizardStore.getState().nextStep()}
    >
      Continue
    </button>
  ),
}));
// Finish stands in for the bar filling. With `realPreparing`, the real
// screen runs beside it, so a test sees whether the plan's team is hired.
let realPreparing = false;
vi.mock("../steps/PreparingStep", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("../steps/PreparingStep")>();
  return {
    PreparingStep: ({
      onComplete,
      canHire,
    }: {
      onComplete: () => void;
      canHire?: boolean;
    }) => (
      <>
        {realPreparing && (
          <actual.PreparingStep onComplete={() => {}} canHire={canHire} />
        )}
        <button data-testid="step-preparing" onClick={onComplete}>
          Finish
        </button>
      </>
    ),
  };
});

let params = new URLSearchParams();
const routerReplace = vi.fn();
vi.mock("next/navigation", () => ({
  useRouter: () => ({
    replace: routerReplace,
    push: vi.fn(),
    refresh: vi.fn(),
  }),
  useSearchParams: () => params,
  usePathname: () => "/onboarding",
}));
let user: User | null;
let authLoading = false;
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    isLoggedIn: !!user,
    isUserLoading: authLoading,
    user,
    refreshSession: vi.fn(),
  }),
}));
let serverDraft: OnboardingWizardProgress | null = null;
let completed = false;
let revision = 0;
const { getState, patchState, completeStep, submitProfile } = vi.hoisted(
  () => ({
    getState: vi.fn(),
    patchState: vi.fn(),
    completeStep: vi.fn(),
    submitProfile: vi.fn(),
  }),
);
vi.mock("@/app/api/__generated__/endpoints/onboarding/onboarding", () => ({
  getV1OnboardingState: getState,
  patchV1UpdateOnboardingState: patchState,
  postV1CompleteOnboardingStep: completeStep,
  postV1SubmitOnboardingProfile: submitProfile,
  getV1CheckIfOnboardingIsCompleted: () =>
    Promise.resolve({ status: 200, data: false }),
}));
const { clearSkippedRecordings } = vi.hoisted(() => ({
  clearSkippedRecordings: vi.fn(),
}));
vi.mock("../steps/BrainDumpStep/recordingStore", () => ({
  clearSkippedRecordings,
}));
let tier = "NO_TIER";
vi.mock("@/app/api/__generated__/endpoints/credits/credits", () => ({
  getGetSubscriptionStatusQueryKey: () => ["/api/credits/subscription"],
  useGetSubscriptionStatus: (opts: {
    query: { select: (res: { status: number; data: unknown }) => unknown };
  }) => ({
    data: opts.query.select({ status: 200, data: { tier } }),
    isLoading: false,
  }),
}));
let trial = {
  ready: true,
  active: false,
  error: undefined as string | undefined,
  retry: vi.fn(),
};
vi.mock("@/services/trials/useTrialCheckoutReturn", () => ({
  useTrialCheckoutReturn: () => trial,
}));
let flags: Record<string, boolean> = {};
vi.mock("@/services/feature-flags/use-get-flag", () => ({
  Flag: {},
  useGetFlag: (flag: string) => !!flags[flag],
  useFlagStatus: (flag: string) => ({
    enabled: !!flags[flag],
    ready: true,
    answered: true,
  }),
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({
    isPaymentEnabled: !!flags.payment,
    isResolved: true,
  }),
}));
let local = false;
vi.mock("@/services/environment", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: { ...actual.environment, isLocal: () => local },
  };
});

beforeEach(() => {
  user = {
    id: "u1",
    email: "reinier@example.com",
    user_metadata: { name: "Reinier Bot" },
  };
  params = new URLSearchParams();
  authLoading = false;
  tier = "NO_TIER";
  local = false;
  flags = { payment: true };
  completed = false;
  revision = 0;
  serverDraft = null;
  trial = { ready: true, active: false, error: undefined, retry: vi.fn() };
  realPreparing = false;
  planConfirmsInPlace = false;
  localStorage.clear();
  sessionStorage.clear();
  useOnboardingWizardStore.getState().reset();
  vi.clearAllMocks();
  getState.mockImplementation(() =>
    Promise.resolve({
      status: 200,
      data: {
        userId: user?.id,
        completedSteps: completed ? ["ONBOARDING_COMPLETE"] : [],
        wizardProgress: serverDraft,
        wizardRevision: revision,
      },
    }),
  );
  patchState.mockImplementation(
    ({ wizardProgress }: { wizardProgress: OnboardingWizardProgress }) => {
      serverDraft = wizardProgress;
      return Promise.resolve({
        status: 200,
        data: { userId: user?.id, wizardRevision: ++revision },
      });
    },
  );
  completeStep.mockResolvedValue({ status: 200 });
  submitProfile.mockResolvedValue({ status: 200 });
  clearSkippedRecordings.mockResolvedValue(undefined);
});
afterEach(() => {
  cleanup();
  removeGtagShim();
  vi.unstubAllEnvs();
});

function makeProgress(overrides: Partial<OnboardingWizardProgress> = {}) {
  const progress = makeBaseProgress(overrides);
  return {
    ...progress,
    completedSteps: Array.from(
      new Set([
        "team",
        "autopilot",
        ...progress.completedSteps,
        ...(["subscription", "connect", "preparing"].includes(
          progress.currentStep,
        ) && progress.completedSteps.includes("painPoints")
          ? ["hire"]
          : []),
      ]),
    ),
  } as OnboardingWizardProgress;
}
async function completePersonalization() {
  for (const key of ["team", "autopilot", "role", "braindump"]) {
    fireEvent.click(await screen.findByTestId(`step-${key}`));
  }
}
function atPaywall() {
  serverDraft = makeProgress({
    currentStep: "subscription",
    completedSteps: ["role", "painPoints"],
  });
}

describe("onboarding before payment", () => {
  it("starts a Microsoft sign-up on its Microsoft 365 connection", async () => {
    // Paywall off, so the connection comes first. With it on, the connection
    // waits until after the plan (store.test.ts).
    flags = {};
    server.use(
      http.get("*/api/auth/sign-in-providers", () =>
        HttpResponse.json({ providers: ["microsoft"] }),
      ),
    );
    render(<OnboardingPage />);
    fireEvent.click(await screen.findByTestId("step-access"));
    expect(await screen.findByTestId("step-team")).toBeDefined();
  });

  it("starts a Google sign-up on its Gmail, Drive and Calendar connection", async () => {
    flags = {};
    server.use(
      http.get("*/api/auth/sign-in-providers", () =>
        HttpResponse.json({ providers: ["google"] }),
      ),
    );
    render(<OnboardingPage />);
    fireEvent.click(await screen.findByTestId("step-access"));
    expect(await screen.findByTestId("step-team")).toBeDefined();
  });

  it.each([
    ["google", GOOGLE_ACCESS_SCOPES],
    ["microsoft", MICROSOFT_BASE_SCOPES],
  ])(
    "leaves the connection step out once a %s sign-in connected everything",
    async (provider, scopes) => {
      flags = {};
      server.use(
        http.get("*/api/auth/sign-in-providers", () =>
          HttpResponse.json({ providers: [provider] }),
        ),
        http.get(`*/api/integrations/${provider}/credentials`, () =>
          HttpResponse.json([
            {
              id: `${provider}-1`,
              provider,
              type: "oauth2",
              title: null,
              username: "pat@example.com",
              scopes: [...scopes],
            },
          ]),
        ),
      );
      render(<OnboardingPage />);
      expect(await screen.findByTestId("step-team")).toBeDefined();
      expect(screen.queryByTestId("step-access")).toBeNull();
    },
  );

  it("keeps the connection step for what a sign-in didn't connect", async () => {
    flags = {};
    server.use(
      http.get("*/api/auth/sign-in-providers", () =>
        HttpResponse.json({ providers: ["google"] }),
      ),
      // Calendar was unticked on Google's screen.
      http.get("*/api/integrations/google/credentials", () =>
        HttpResponse.json([
          {
            id: "google-1",
            provider: "google",
            type: "oauth2",
            title: null,
            username: "pat@gmail.com",
            scopes: GOOGLE_ACCESS_SCOPES.filter(
              (scope) => !scope.includes("calendar"),
            ),
          },
        ]),
      ),
    );
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-access")).toBeDefined();
  });

  it("collects role and pain points before showing the card requirement", async () => {
    render(<OnboardingPage />);
    await completePersonalization();
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    expect(completeStep).not.toHaveBeenCalled();
    expect(submitProfile).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    expect(await screen.findByTestId("step-braindump")).toBeDefined();
  });

  it("opens every step at its top, however far down the one before it was left", async () => {
    const scrollTo = vi.spyOn(window, "scrollTo").mockImplementation(() => {});
    const scrollY = vi.spyOn(window, "scrollY", "get").mockReturnValue(0);
    onTestFinished(() => {
      scrollTo.mockRestore();
      scrollY.mockRestore();
    });
    render(<OnboardingPage />);
    const team = await screen.findByTestId("step-team");
    expect(scrollTo).not.toHaveBeenCalled();

    scrollY.mockReturnValue(120);
    fireEvent.click(team);

    expect(await screen.findByTestId("step-autopilot")).toBeDefined();
    expect(scrollTo).toHaveBeenCalledWith(0, 0);
  });

  it("calls the step's own Back, when it has one, in place of going to the previous step", async () => {
    render(<OnboardingPage />);
    await completePersonalization();
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    const stepBack = vi.fn();
    act(() => useOnboardingWizardStore.getState().setStepBack(stepBack));

    fireEvent.click(screen.getByRole("button", { name: "Back" }));

    expect(stepBack).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("step-subscription")).toBeDefined();
    expect(screen.queryByTestId("step-braindump")).toBeNull();
  });

  it("goes from the brain dump straight to the plan and trial, with no hire step", async () => {
    flags = { payment: true };
    render(<OnboardingPage />);
    for (const key of ["team", "autopilot", "role", "braindump"]) {
      fireEvent.click(await screen.findByTestId(`step-${key}`));
    }
    const step = await screen.findByTestId("step-subscription");
    expect(step.dataset.paywall).toBe("true");
    expect(screen.queryByTestId("step-hire")).toBeNull();
    expect(useOnboardingWizardStore.getState().completedSteps).not.toContain(
      "hire",
    );
  });

  it("resumes a draft saved on the retired hire step at the plan step", async () => {
    serverDraft = makeBaseProgress({
      currentStep: "hire",
      completedSteps: ["team", "autopilot", "role", "painPoints", "hire"],
      hiredTemplateIds: ["maria"],
    });
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    expect(useOnboardingWizardStore.getState().hiredTemplateIds).toEqual([
      "maria",
    ]);
  });

  it("restores answers, hires and semantic progress in a fresh session", async () => {
    serverDraft = makeProgress({
      currentStep: "subscription",
      completedSteps: ["role", "painPoints"],
      otherRole: "Platform",
      selectedBilling: "yearly",
      hiredTemplateIds: ["maria"],
    });
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    expect(useOnboardingWizardStore.getState()).toMatchObject({
      role: "Engineering",
      otherRole: "Platform",
      painPoints: ["Reporting"],
      selectedBilling: "yearly",
      hiredTemplateIds: ["maria"],
    });
  });

  it.each(["subscription", "trial"])(
    "restores a cancelled %s checkout at the final paywall",
    async (kind) => {
      atPaywall();
      params = new URLSearchParams(`${kind}=cancelled`);
      render(<OnboardingPage />);
      expect(await screen.findByTestId("step-subscription")).toBeDefined();
      expect(useOnboardingWizardStore.getState().role).toBe("Engineering");
      expect(completeStep).not.toHaveBeenCalled();
    },
  );

  it.each(["subscription", "trial"])(
    "resumes after a verified %s checkout at connectTools without replaying onboarding",
    async (kind) => {
      atPaywall();
      params = new URLSearchParams(`${kind}=success&step=preparing`);
      if (kind === "trial") trial.active = true;
      else tier = "PRO";
      render(<OnboardingPage />);
      const connectTools = await screen.findByTestId("step-connect-tools");
      expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
      fireEvent.click(connectTools);
      expect(await screen.findByTestId("step-preparing")).toBeDefined();
      await waitFor(() =>
        expect(submitProfile).toHaveBeenCalledWith(
          {
            user_name: "Reinier",
            user_role: "Engineering",
            pain_points: ["Reporting"],
          },
          expect.objectContaining({ signal: expect.any(AbortSignal) }),
        ),
      );
      fireEvent.click(screen.getByTestId("step-preparing"));
      await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
      expect(completeStep).toHaveBeenCalledWith({
        step: "ONBOARDING_COMPLETE",
      });
      // A skipped brain-dump take is kept for Back only until here.
      expect(clearSkippedRecordings).toHaveBeenCalledWith("u1");
    },
  );

  it("shows connectTools after a plan confirmed without a checkout", async () => {
    atPaywall();
    planConfirmsInPlace = true;
    render(<OnboardingPage />);
    fireEvent.click(await screen.findByTestId("step-subscription"));
    expect(await screen.findByTestId("step-connect-tools")).toBeDefined();
    expect(screen.queryByTestId("step-preparing")).toBeNull();
    expect(completeStep).not.toHaveBeenCalled();
  });

  it("never exposes connectTools before the paywall, even when requested by URL or draft", async () => {
    serverDraft = makeProgress({
      currentStep: "connectTools",
      completedSteps: ["role", "painPoints", "subscription"],
    });
    params = new URLSearchParams("step=connectTools");
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    expect(screen.queryByTestId("step-connect-tools")).toBeNull();
  });

  it("waits for trial confirmation before changing its return URL", async () => {
    atPaywall();
    params = new URLSearchParams("trial=success");
    trial.ready = false;
    const view = render(<OnboardingPage />);
    expect(
      screen.getByText("Confirming your trial and card setup…"),
    ).toBeDefined();
    expect(routerReplace).not.toHaveBeenCalled();
    trial = { ...trial, ready: true, active: true };
    view.rerender(<OnboardingPage />);
    expect(await screen.findByTestId("step-connect-tools")).toBeDefined();
  });

  it("never trusts success query parameters or completed subscription drafts as entitlement", async () => {
    serverDraft = makeProgress({
      currentStep: "preparing",
      completedSteps: ["role", "painPoints", "subscription"],
    });
    params = new URLSearchParams("step=preparing&subscription=success");
    render(<OnboardingPage />);
    expect(
      await screen.findByText("Confirming your subscription…"),
    ).toBeDefined();
    expect(completeStep).not.toHaveBeenCalled();
    expect(screen.queryByTestId("step-preparing")).toBeNull();
  });

  it("remaps a payment slot removed by a paid plan without skipping content", async () => {
    tier = "PRO";
    serverDraft = makeProgress({
      currentStep: "subscription",
      completedSteps: ["role"],
    });
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-braindump")).toBeDefined();
    expect(screen.queryByTestId("step-subscription")).toBeNull();
  });

  it("restores missing intro steps from a legacy draft", async () => {
    serverDraft = makeBaseProgress({
      currentStep: "subscription",
      completedSteps: ["role", "painPoints"],
    });
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-team")).toBeDefined();
  });

  it.each(["7", "2.5", "foo", "preparing"])(
    "ignores unsafe legacy or unreached progress %s",
    async (step) => {
      params = new URLSearchParams(`step=${step}`);
      sessionStorage.setItem("autogpt:onboarding-highest-step", "7");
      sessionStorage.setItem(
        "onboarding-wizard",
        JSON.stringify({ state: { role: "Another user" } }),
      );
      render(<OnboardingPage />);
      expect(await screen.findByTestId("step-team")).toBeDefined();
      expect(useOnboardingWizardStore.getState().role).toBe("");
    },
  );

  it("keeps self-host connection after the plan", async () => {
    flags.payment = false;
    local = true;
    serverDraft = makeProgress({
      currentStep: "connect",
      completedSteps: ["role", "painPoints", "subscription"],
    });
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-connect")).toBeDefined();
  });

  it("shows a self-hosted user the plan before the connection", async () => {
    flags.payment = false;
    local = true;
    serverDraft = makeProgress({
      currentStep: "connect",
      completedSteps: ["role", "painPoints"],
    });
    render(<OnboardingPage />);
    const plan = await screen.findByTestId("step-subscription");
    expect(plan.dataset.paywall).toBe("false");
    fireEvent.click(plan);
    expect(await screen.findByTestId("step-connect")).toBeDefined();
  });

  it("holds onboarding while authentication is loading", () => {
    authLoading = true;
    render(<OnboardingPage />);
    expect(screen.queryByTestId("step-role")).toBeNull();
    expect(screen.getByRole("status").textContent).toBe("Loading your setup…");
    const placeholder = screen.getByTestId("onboarding-placeholder");
    const bones = placeholder.querySelectorAll('[data-slot="skeleton"]');
    expect(bones.length).toBeGreaterThan(0);
    // The page's own background is bg-surface-hover, which would hide them.
    bones.forEach((bone) =>
      expect(bone.className).not.toContain("bg-surface-hover"),
    );
    expect(getState).not.toHaveBeenCalled();
  });

  it("redirects completed users without rendering or resaving their draft", async () => {
    completed = true;
    render(<OnboardingPage />);
    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
    // /copilot redirects to /home, and that second navigation from this page
    // crashes the App Router (#15155).
    expect(routerReplace).not.toHaveBeenCalledWith("/copilot");
    expect(screen.queryByTestId("step-role")).toBeNull();
    expect(patchState).not.toHaveBeenCalled();
    expect(clearSkippedRecordings).toHaveBeenCalledWith("u1");
  });

  it("does not drop progress or redirect when completion fails", async () => {
    atPaywall();
    tier = "PRO";
    completeStep.mockRejectedValue(new Error("offline"));
    render(<OnboardingPage />);
    fireEvent.click(await screen.findByTestId("step-connect-tools"));
    fireEvent.click(await screen.findByTestId("step-preparing"));
    expect(await screen.findByText(/couldn't finish setting up/)).toBeDefined();
    expect(routerReplace).not.toHaveBeenCalledWith("/home");
    expect(localStorage.getItem(progressStorageKey("u1"))).not.toBeNull();
    expect(clearSkippedRecordings).not.toHaveBeenCalled();
  });
});

describe("hiring the plan's team", () => {
  function serveHire() {
    const hires = { count: 0 };
    server.use(
      getGetBrainDumpPlanMockHandler200({
        ready: true,
        source: "llm",
        skipped_dump: false,
        heard: "You run a bakery.",
        team: [{ template_id: "tpl-maria", name: "Maria", role: "Sales" }],
        tasks: [],
      }),
      http.post("*/api/onboarding/brain-dump/plan/hire", () => {
        hires.count += 1;
        return HttpResponse.json({
          hired: [
            { template_id: "tpl-maria", expert_id: "e-1", name: "Maria" },
          ],
          failed: [],
        });
      }),
    );
    return hires;
  }

  beforeEach(() => {
    realPreparing = true;
  });

  it("hires the team once the trial is confirmed", async () => {
    const hires = serveHire();
    atPaywall();
    params = new URLSearchParams("trial=success&step=preparing");
    trial.active = true;
    render(<OnboardingPage />);

    fireEvent.click(await screen.findByTestId("step-connect-tools"));
    expect(await screen.findByText("Hiring Maria")).toBeDefined();
    await waitFor(() => expect(hires.count).toBe(1));
  });

  it("hires nobody for a user who has not paid, even with a draft at preparing", async () => {
    const hires = serveHire();
    serverDraft = makeProgress({
      currentStep: "preparing",
      completedSteps: ["role", "painPoints", "subscription"],
    });
    params = new URLSearchParams("step=preparing");
    render(<OnboardingPage />);

    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    expect(screen.queryByTestId("step-preparing")).toBeNull();
    expect(hires.count).toBe(0);
  });
});

describe("draft recovery", () => {
  it("saves the role to the account once its step is left, and keeps it at the paywall", async () => {
    render(<OnboardingPage />);
    fireEvent.click(await screen.findByTestId("step-team"));
    fireEvent.click(await screen.findByTestId("step-autopilot"));
    await screen.findByTestId("step-role");
    act(() => useOnboardingWizardStore.getState().setRole("Other"));
    act(() => useOnboardingWizardStore.getState().setOtherRole("Dentist"));
    fireEvent.click(screen.getByTestId("step-role"));
    await screen.findByTestId("step-braindump");
    await waitFor(() =>
      expect(serverDraft).toMatchObject({
        currentStep: "painPoints",
        completedSteps: expect.arrayContaining(["role"]),
        role: "Other",
        otherRole: "Dentist",
      }),
    );
    fireEvent.click(screen.getByTestId("step-braindump"));
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    await waitFor(() =>
      expect(serverDraft).toMatchObject({
        currentStep: "subscription",
        completedSteps: expect.arrayContaining(["role", "painPoints"]),
        role: "Other",
        otherRole: "Dentist",
      }),
    );
    expect(submitProfile).not.toHaveBeenCalled();
    expect(completeStep).not.toHaveBeenCalled();
  });

  it("saves each step in the background without holding navigation", async () => {
    patchState.mockImplementation(() => new Promise(() => {}));
    render(<OnboardingPage />);
    await completePersonalization();
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    const localDraft = JSON.parse(
      localStorage.getItem(progressStorageKey("u1"))!,
    );
    expect(localDraft.progress.currentStep).toBe("subscription");
    expect(localDraft.pending).toBe(true);
  });

  it("recovers unsaved local answers over an older server snapshot", async () => {
    localStorage.setItem(
      progressStorageKey("u1"),
      JSON.stringify({
        pending: true,
        revision: 0,
        progress: makeProgress({
          currentStep: "painPoints",
          completedSteps: ["role"],
          role: "Design",
        }),
      }),
    );
    serverDraft = makeProgress({ role: "Old answer" });
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-braindump")).toBeDefined();
    expect(useOnboardingWizardStore.getState().role).toBe("Design");
    await waitFor(() =>
      expect(patchState).toHaveBeenCalledWith(
        expect.objectContaining({
          wizardProgress: expect.objectContaining({ role: "Design" }),
        }),
        expect.anything(),
      ),
    );
  });

  it("surfaces failed loads instead of overwriting an inaccessible account draft", async () => {
    getState.mockRejectedValue(new Error("offline"));
    render(<OnboardingPage />);
    expect(await screen.findByText(/couldn't restore/)).toBeDefined();
    expect(screen.queryByTestId("step-role")).toBeNull();
    expect(patchState).not.toHaveBeenCalled();
  });

  it("surfaces save failures while allowing continuation", async () => {
    patchState.mockRejectedValue(new Error("offline"));
    render(<OnboardingPage />);
    for (const key of ["team", "autopilot", "role"])
      fireEvent.click(await screen.findByTestId(`step-${key}`));
    expect(
      await screen.findByText(/couldn't save your progress/),
    ).toBeDefined();
    fireEvent.click(screen.getByTestId("step-braindump"));
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
  });

  it("discards in-memory answers on account switch and never saves them for the next user", async () => {
    atPaywall();
    const view = render(<OnboardingPage />);
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    await act(async () => {
      await useOnboardingWizardStore.getState().flushProgress?.();
    });
    user = { id: "u2", email: "other@example.com", user_metadata: {} };
    serverDraft = null;
    patchState.mockClear();
    view.rerender(<OnboardingPage />);
    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(useOnboardingWizardStore.getState().role).toBe("");
    fireEvent.click(screen.getByTestId("step-team"));
    await act(async () => {
      await useOnboardingWizardStore.getState().flushProgress?.();
    });
    expect(patchState).toHaveBeenCalledWith(
      expect.objectContaining({
        wizardProgress: expect.objectContaining({ role: "" }),
      }),
      expect.anything(),
    );
  });
});

it("holds a paid-checkout return until its webhook updates entitlement", async () => {
  atPaywall();
  params = new URLSearchParams("subscription=success&step=preparing");
  const view = render(<OnboardingPage />);
  expect(
    await screen.findByText("Confirming your subscription…"),
  ).toBeDefined();
  expect(screen.queryByTestId("step-subscription")).toBeNull();
  tier = "PRO";
  view.rerender(<OnboardingPage />);
  expect(await screen.findByTestId("step-connect-tools")).toBeDefined();
  expect(useOnboardingWizardStore.getState().role).toBe("Engineering");
});

it("ignores a late draft response from an account that has been switched away", async () => {
  let release: ((value: unknown) => void) | undefined;
  getState.mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        release = resolve;
      }),
  );
  const view = render(<OnboardingPage />);
  user = { id: "u2", email: "other@example.com", user_metadata: {} };
  view.rerender(<OnboardingPage />);
  expect(await screen.findByTestId("step-team")).toBeDefined();
  await act(async () => {
    release?.({
      status: 200,
      data: {
        userId: "u1",
        completedSteps: [],
        wizardRevision: 0,
        wizardProgress: makeProgress({ role: "Private old answer" }),
      },
    });
  });
  expect(useOnboardingWizardStore.getState().role).toBe("");
  expect(useOnboardingWizardStore.getState().userID).toBe("u2");
});

it("asks before replacing a stale local draft with another session's progress", async () => {
  localStorage.setItem(
    progressStorageKey("u1"),
    JSON.stringify({
      pending: true,
      revision: 0,
      progress: makeProgress({ role: "Local answer" }),
    }),
  );
  serverDraft = makeProgress({ role: "Newer answer" });
  revision = 2;
  render(<OnboardingPage />);
  fireEvent.click(
    await screen.findByRole("button", { name: "Reload latest progress" }),
  );
  expect(await screen.findByTestId("step-role")).toBeDefined();
  expect(useOnboardingWizardStore.getState().role).toBe("Newer answer");
});

it("recognizes a successful save whose response was lost before navigation", async () => {
  const draft = makeProgress({
    currentStep: "painPoints",
    completedSteps: ["role"],
  });
  localStorage.setItem(
    progressStorageKey("u1"),
    JSON.stringify({ pending: true, revision: 0, progress: draft }),
  );
  serverDraft = draft;
  revision = 1;
  render(<OnboardingPage />);
  expect(await screen.findByTestId("step-braindump")).toBeDefined();
  expect(
    screen.queryByRole("button", { name: "Reload latest progress" }),
  ).toBeNull();
  await act(async () => {
    await useOnboardingWizardStore.getState().flushProgress?.();
  });
  expect(patchState).not.toHaveBeenCalled();
  expect(
    JSON.parse(localStorage.getItem(progressStorageKey("u1"))!),
  ).toMatchObject({
    pending: false,
    revision: 1,
  });
  await act(async () => {
    useOnboardingWizardStore.getState().setRole("Design");
    await useOnboardingWizardStore.getState().flushProgress?.();
  });
  expect(patchState).toHaveBeenCalledWith(
    expect.objectContaining({ wizardRevision: 1 }),
    expect.anything(),
  );
});

it("surfaces a revision conflict without overwriting newer server answers", async () => {
  patchState.mockRejectedValue({ status: 409 });
  render(<OnboardingPage />);
  fireEvent.click(await screen.findByTestId("step-team"));
  expect(
    await screen.findByRole("button", { name: "Reload latest progress" }),
  ).toBeDefined();
  expect(screen.queryByTestId("step-role")).toBeNull();
  expect(
    JSON.parse(localStorage.getItem(progressStorageKey("u1"))!).pending,
  ).toBe(true);
});

it("reports onboarding completion to Google Ads once after confirmed completion", async () => {
  vi.stubEnv("NEXT_PUBLIC_GOOGLE_ADS_ID", "AW-123");
  vi.stubEnv(
    "NEXT_PUBLIC_GOOGLE_ADS_CONVERSION_LABELS",
    "onboarding_complete=OC",
  );
  const calls = installGtagShim();
  atPaywall();
  tier = "PRO";
  render(<OnboardingPage />);
  fireEvent.click(await screen.findByTestId("step-connect-tools"));
  const finish = await screen.findByTestId("step-preparing");
  fireEvent.click(finish);
  fireEvent.click(finish);
  await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
  expect(calls.filter((call) => call[1] === "conversion")).toHaveLength(1);
  expect(completeStep).toHaveBeenCalledOnce();
});

it("reports no Ads completion when the server rejects completion", async () => {
  vi.stubEnv("NEXT_PUBLIC_GOOGLE_ADS_ID", "AW-123");
  vi.stubEnv(
    "NEXT_PUBLIC_GOOGLE_ADS_CONVERSION_LABELS",
    "onboarding_complete=OC",
  );
  const calls = installGtagShim();
  atPaywall();
  tier = "PRO";
  completeStep.mockRejectedValue(new Error("offline"));
  render(<OnboardingPage />);
  fireEvent.click(await screen.findByTestId("step-connect-tools"));
  fireEvent.click(await screen.findByTestId("step-preparing"));
  expect(await screen.findByText(/couldn't finish setting up/)).toBeDefined();
  expect(calls.filter((call) => call[1] === "conversion")).toEqual([]);
});

it.each(["", "Other"])(
  "returns an incomplete %s role to editing before completing onboarding",
  async (role) => {
    serverDraft = makeProgress({
      currentStep: "preparing",
      completedSteps: ["role", "painPoints", "connectTools"],
      role,
      otherRole: "   ",
    });
    tier = "PRO";
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-role")).toBeDefined();
    expect(submitProfile).not.toHaveBeenCalled();
    expect(completeStep).not.toHaveBeenCalled();
    act(() => useOnboardingWizardStore.getState().setRole("Design"));
    fireEvent.click(screen.getByTestId("step-role"));
    fireEvent.click(await screen.findByTestId("step-braindump"));
    fireEvent.click(await screen.findByTestId("step-connect-tools"));
    fireEvent.click(await screen.findByTestId("step-preparing"));
    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
    expect(submitProfile).toHaveBeenCalledWith(
      expect.objectContaining({ user_role: "Design" }),
      expect.anything(),
    );
    expect(completeStep).toHaveBeenCalledOnce();
  },
);

it("rejects a response for another signed-in account without hydrating or caching it", async () => {
  getState.mockResolvedValue({
    status: 200,
    data: {
      userId: "another-user",
      wizardRevision: 0,
      completedSteps: [],
      wizardProgress: makeProgress({ role: "Private answer" }),
    },
  });
  render(<OnboardingPage />);
  expect(await screen.findByText(/signed-in account changed/)).toBeDefined();
  expect(useOnboardingWizardStore.getState().role).toBe("");
  expect(localStorage.getItem(progressStorageKey("u1"))).toBeNull();
  expect(patchState).not.toHaveBeenCalled();
});

describe("profile saving before completion", () => {
  it("saves an account that gave no name with no name, not its address", async () => {
    user = {
      id: "u1",
      email: "jane.doe87@example.com",
      user_metadata: { name: "" },
    };
    atPaywall();
    tier = "PRO";
    render(<OnboardingPage />);
    fireEvent.click(await screen.findByTestId("step-preparing"));
    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
    expect(submitProfile).toHaveBeenCalledWith(
      expect.objectContaining({ user_name: "" }),
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    expect(completeStep).toHaveBeenCalledOnce();
  });

  it("waits for the in-flight profile save before completing or clearing the draft", async () => {
    atPaywall();
    tier = "PRO";
    let release: ((value: unknown) => void) | undefined;
    submitProfile.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          release = resolve;
        }),
    );
    render(<OnboardingPage />);
    fireEvent.click(await screen.findByTestId("step-connect-tools"));
    fireEvent.click(await screen.findByTestId("step-preparing"));
    await act(async () => {
      await useOnboardingWizardStore.getState().flushProgress?.();
    });
    expect(submitProfile).toHaveBeenCalledOnce();
    expect(completeStep).not.toHaveBeenCalled();
    expect(routerReplace).not.toHaveBeenCalledWith("/home");
    expect(localStorage.getItem(progressStorageKey("u1"))).not.toBeNull();
    await act(async () => release?.({ status: 200 }));
    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
    expect(submitProfile).toHaveBeenCalledOnce();
    expect(completeStep).toHaveBeenCalledOnce();
    expect(localStorage.getItem(progressStorageKey("u1"))).toBeNull();
  });

  it.each(["network", "http"])(
    "keeps a %s profile-save failure visible and retries before completion",
    async (failure) => {
      atPaywall();
      tier = "PRO";
      if (failure === "network")
        submitProfile.mockRejectedValue(new Error("offline"));
      else submitProfile.mockResolvedValue({ status: 503 });
      render(<OnboardingPage />);
      fireEvent.click(await screen.findByTestId("step-connect-tools"));
      expect(
        await screen.findByText(/couldn't save your profile/i),
      ).toBeDefined();
      fireEvent.click(screen.getByTestId("step-preparing"));
      await waitFor(() => expect(submitProfile).toHaveBeenCalledTimes(2));
      expect(completeStep).not.toHaveBeenCalled();
      expect(routerReplace).not.toHaveBeenCalledWith("/home");
      expect(localStorage.getItem(progressStorageKey("u1"))).not.toBeNull();
      submitProfile.mockResolvedValue({ status: 200 });
      fireEvent.click(screen.getByRole("button", { name: /try again/i }));
      await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
      expect(submitProfile).toHaveBeenCalledTimes(3);
      expect(completeStep).toHaveBeenCalledOnce();
    },
  );

  it("does not complete either account when an old profile save resolves after switching users", async () => {
    atPaywall();
    tier = "PRO";
    let release: ((value: unknown) => void) | undefined;
    submitProfile.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          release = resolve;
        }),
    );
    const view = render(<OnboardingPage />);
    fireEvent.click(await screen.findByTestId("step-connect-tools"));
    fireEvent.click(await screen.findByTestId("step-preparing"));
    await act(async () => {
      await useOnboardingWizardStore.getState().flushProgress?.();
    });
    user = { id: "u2", email: "other@example.com", user_metadata: {} };
    serverDraft = null;
    view.rerender(<OnboardingPage />);
    expect(await screen.findByTestId("step-team")).toBeDefined();
    await act(async () => release?.({ status: 200 }));
    expect(completeStep).not.toHaveBeenCalled();
    expect(routerReplace).not.toHaveBeenCalledWith("/home");
    expect(useOnboardingWizardStore.getState().userID).toBe("u2");
    expect(localStorage.getItem(progressStorageKey("u1"))).not.toBeNull();
  });
});

it("lets a new account finish while the previous account's profile save is outstanding", async () => {
  atPaywall();
  tier = "PRO";
  let release: ((value: unknown) => void) | undefined;
  submitProfile.mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        release = resolve;
      }),
  );
  const view = render(<OnboardingPage />);
  fireEvent.click(await screen.findByTestId("step-connect-tools"));
  fireEvent.click(await screen.findByTestId("step-preparing"));
  await act(async () => {
    await useOnboardingWizardStore.getState().flushProgress?.();
  });
  user = { id: "u2", email: "other@example.com", user_metadata: {} };
  serverDraft = makeProgress({
    currentStep: "preparing",
    completedSteps: ["role", "painPoints", "connectTools"],
    role: "Design",
  });
  view.rerender(<OnboardingPage />);
  await waitFor(() => expect(submitProfile).toHaveBeenCalledTimes(2));
  fireEvent.click(await screen.findByTestId("step-preparing"));
  await waitFor(() => expect(completeStep).toHaveBeenCalledOnce());
  expect(routerReplace).toHaveBeenCalledWith("/home");
  await act(async () => release?.({ status: 200 }));
  expect(completeStep).toHaveBeenCalledOnce();
  expect(screen.queryByText(/couldn't save your profile/i)).toBeNull();
});

describe("a setup that is slow to load (#16965)", () => {
  const SLOW = "Your setup is taking longer than usual";
  const REPORT = "Onboarding setup did not load in time";

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("says so, offers a reload and reports it once when the account never arrives", async () => {
    // The page's sign-in check never reports the account.
    user = null;
    render(<OnboardingPage />);
    expect(screen.getByRole("status").textContent).toBe("Loading your setup…");

    await act(() => vi.advanceTimersByTimeAsync(SETUP_LOAD_DEADLINE_MS - 1));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(Sentry.captureMessage).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTimeAsync(1));

    const notice = screen.getByRole("alert");
    expect(notice.textContent).toContain(SLOW);
    // Focus moves to the notice that replaced the placeholder; it is named by
    // its title, so focusing it doesn't read the whole alert out again.
    expect(document.activeElement).toBe(
      screen.getByRole("group", { name: SLOW }),
    );
    expect(Sentry.captureMessage).toHaveBeenCalledOnce();
    expect(Sentry.captureMessage).toHaveBeenCalledWith(
      REPORT,
      expect.objectContaining({
        level: "warning",
        tags: expect.objectContaining({
          waiting_for: expect.stringContaining("account"),
        }),
      }),
    );
    const reload = vi
      .spyOn(window.location, "reload")
      .mockImplementation(() => {});
    fireEvent.click(screen.getByRole("button", { name: "Reload" }));
    expect(reload).toHaveBeenCalledOnce();
  });

  it("reports one slow setup once, even when the placeholder remounts", async () => {
    user = null;
    const view = render(<OnboardingPage />);
    await act(() => vi.advanceTimersByTimeAsync(SETUP_LOAD_DEADLINE_MS));
    expect(screen.getByRole("alert")).toBeDefined();

    // The page moves to another loading state and back.
    trial = { ...trial, ready: false };
    view.rerender(<OnboardingPage />);
    expect(screen.queryByRole("alert")).toBeNull();
    trial = { ...trial, ready: true };
    view.rerender(<OnboardingPage />);
    await act(() => vi.advanceTimersByTimeAsync(SETUP_LOAD_DEADLINE_MS));

    expect(screen.getByRole("alert")).toBeDefined();
    expect(Sentry.captureMessage).toHaveBeenCalledOnce();
  });

  it("still opens the wizard when the account arrives after the notice", async () => {
    user = null;
    const view = render(<OnboardingPage />);
    await act(() => vi.advanceTimersByTimeAsync(SETUP_LOAD_DEADLINE_MS));
    expect(screen.getByRole("alert").textContent).toContain(SLOW);

    user = {
      id: "u1",
      email: "reinier@example.com",
      user_metadata: { name: "Reinier Bot" },
    };
    view.rerender(<OnboardingPage />);

    await vi.waitFor(() =>
      expect(screen.getByTestId("step-team")).toBeDefined(),
    );
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("neither shows the notice nor reports while the account is known", async () => {
    // A slow but healthy load: the account is there, the progress read isn't.
    getState.mockImplementation(() => new Promise(() => {}));
    render(<OnboardingPage />);

    await act(() => vi.advanceTimersByTimeAsync(SETUP_LOAD_DEADLINE_MS * 2));

    expect(screen.getByTestId("onboarding-placeholder")).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(Sentry.captureMessage).not.toHaveBeenCalled();
  });

  it("neither shows the notice nor reports when the account arrives in time", async () => {
    // The account comes in before the deadline; the progress read still hangs.
    getState.mockImplementation(() => new Promise(() => {}));
    const account = user;
    user = null;
    const view = render(<OnboardingPage />);
    await act(() => vi.advanceTimersByTimeAsync(SETUP_LOAD_DEADLINE_MS - 1));

    user = account;
    view.rerender(<OnboardingPage />);
    await act(() => vi.advanceTimersByTimeAsync(SETUP_LOAD_DEADLINE_MS * 2));

    expect(screen.getByTestId("onboarding-placeholder")).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(Sentry.captureMessage).not.toHaveBeenCalled();
  });

  it("gives a later wait for the account a full deadline of its own", async () => {
    getState.mockImplementation(() => new Promise(() => {}));
    const account = user;
    user = null;
    const view = render(<OnboardingPage />);
    await act(() => vi.advanceTimersByTimeAsync(SETUP_LOAD_DEADLINE_MS));
    expect(screen.getByRole("alert")).toBeDefined();

    user = account;
    view.rerender(<OnboardingPage />);
    expect(screen.queryByRole("alert")).toBeNull();
    user = null;
    view.rerender(<OnboardingPage />);

    expect(screen.queryByRole("alert")).toBeNull();
    await act(() => vi.advanceTimersByTimeAsync(SETUP_LOAD_DEADLINE_MS - 1));
    expect(screen.queryByRole("alert")).toBeNull();
    await act(() => vi.advanceTimersByTimeAsync(1));
    expect(screen.getByRole("alert")).toBeDefined();
  });
});

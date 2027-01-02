import {
  getGetSubscriptionStatusMockHandler200,
  getGetSubscriptionStatusResponseMock200,
} from "@/app/api/__generated__/endpoints/credits/credits.msw";
import {
  getGetV1OnboardingStateResponseMock,
  getPatchV1UpdateOnboardingStateResponseMock,
} from "@/app/api/__generated__/endpoints/onboarding/onboarding.msw";
import { getGetV2ListPendingInvitationsForCurrentUserMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import { getGetV2GetPersonalOrganizationContextResponseMock } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { OnboardingStep } from "@/app/api/__generated__/models/onboardingStep";
import type { OnboardingWizardProgress } from "@/app/api/__generated__/models/onboardingWizardProgress";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import type { UserOnboardingUpdate } from "@/app/api/__generated__/models/userOnboardingUpdate";
import type { WaitingPlanTerms } from "@/app/api/__generated__/models/waitingPlanTerms";
import { Providers } from "@/app/providers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import {
  fireEvent,
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { focusManager, onlineManager } from "@tanstack/react-query";
import { render as renderTheApp } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { type ReactNode, useState } from "react";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import { TEAM_PLAN_REFRESH_MS } from "@/app/(platform)/PaywallGate/useWaitingTeamPlan";
import OnboardingPage from "../page";
import { useOnboardingWizardStore } from "../store";
import { landDraftSave, type StoredDraft } from "./draft-save-rule";
import { makeProgress } from "./progress-fixture";

// A company buys a team plan and invites its employees. A brand-new employee
// has no plan of their own (NO_TIER) and payments are on, but the company's
// plan covers them, which their personal organization's answer says
// (`covering_org_id`): onboarding opens the company's organization before its
// first step, whatever this browser had open, and never asks them to start a
// trial or subscribe. Without that plan, the same person still meets the plan
// step and its paywall, in their personal organization.
//
// The subscription status, the personal organization's answer and the
// payment setting come over the network (MSW); the steps are stand-ins that
// move the wizard on, as in page.test.tsx.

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
const reportedSteps = vi.hoisted((): string[] => []);
vi.mock("../tracking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../tracking")>()),
  trackOnboardingStep: (step: string) => reportedSteps.push(step),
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
// The app's own providers render around the wizard in one test; what they
// report to outside services is left out.
vi.mock("@/providers/posthog/posthog-provider", () => ({
  PostHogProvider: ({ children }: { children: ReactNode }) => children,
  PostHogPageViewTracker: () => null,
  PostHogUserTracker: () => null,
}));
vi.mock("@/components/monitor/SentryUserTracker", () => ({
  SentryUserTracker: () => null,
}));
vi.mock("@/services/analytics/AdsConversionTracker", () => ({
  AdsConversionTracker: () => null,
}));
vi.mock("@/services/analytics/AttributionReporter", () => ({
  AttributionReporter: () => null,
}));
vi.mock("next-themes", () => ({
  ThemeProvider: ({ children }: { children: ReactNode }) => children,
}));
vi.mock("nuqs/adapters/next/app", async () => {
  const { NuqsTestingAdapter } = await import("nuqs/adapters/testing");
  return { NuqsAdapter: NuqsTestingAdapter };
});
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

const TERMS = {
  tier: "BUSINESS",
  seats: 15,
  ends_at: new Date("2027-07-01T00:00:00Z"),
  credits: 250_000,
  version: "as-shown",
} as const;
const PLAN_CHANGED =
  "Your team plan changed while this page was open, so nothing was created. Check the terms above, then create it. If you didn't expect the change, reply to the person you bought it from.";
const PLAN_CHANGED_MEANWHILE =
  "Your team plan changed while this page was open. Check the terms above, then create it. If you didn't expect the change, reply to the person you bought it from.";
const NO_TERMS =
  "We can't show your team plan's terms right now, so nothing was created. Try again in a moment. If that doesn't help, reply to the person you bought it from.";
const CHECK_TERMS =
  "Nothing was created yet. Check the terms above, then create it.";
const PERSONAL_ORG = "personal-org";
const COMPANY_ORG = "company-org";
let readsOfTheAccount = 0;

// Someone with no plan of their own, and the organization whose plan covers
// them, as their personal organization's answer names it. Their personal
// organization is the one this browser has open.
function serveAccount({
  covered,
  teamPlanWaiting = false,
  teamPlanName = null,
  teamPlanAbout = null,
  teamPlanTerms = TERMS,
}: {
  covered: boolean;
  teamPlanWaiting?: boolean | null;
  teamPlanName?: string | null;
  teamPlanAbout?: string | null;
  teamPlanTerms?: WaitingPlanTerms | null;
}) {
  server.use(
    getGetSubscriptionStatusMockHandler200(
      getGetSubscriptionStatusResponseMock200({
        tier: "NO_TIER",
        pending_tier: null,
        pending_tier_effective_at: null,
        pending_billing_cycle: null,
      }),
    ),
    http.get("*/api/orgs/default", () => {
      readsOfTheAccount += 1;
      return HttpResponse.json(
        getGetV2GetPersonalOrganizationContextResponseMock({
          id: PERSONAL_ORG,
          is_personal: true,
          covering_org_id: covered ? COMPANY_ORG : null,
          team_plan_waiting: teamPlanWaiting,
          team_plan_organization_name: teamPlanName,
          team_plan_about: teamPlanAbout,
          team_plan_terms: teamPlanWaiting ? teamPlanTerms : null,
        }),
      );
    }),
  );
  useOrgTeamStore.setState({ activeOrgID: PERSONAL_ORG, isLoaded: true });
}

const NORTHWIND: UserInvitationResponse = {
  id: "inv-northwind",
  org_id: COMPANY_ORG,
  org_name: "Northwind",
  org_slug: "northwind",
  is_admin: false,
  is_billing_manager: false,
  expires_at: new Date("2026-12-29T17:00:00Z"),
  created_at: new Date("2026-12-21T12:00:00Z"),
};

/** The invitations that wait, and what joining the first does. */
function invite(onJoin: () => void, waiting = [NORTHWIND]) {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  onTestFinished(() => void vi.unstubAllEnvs());
  server.use(
    getGetV2ListPendingInvitationsForCurrentUserMockHandler(() => waiting),
    http.post("*/api/invitations/by-id/inv-northwind/accept", () => {
      onJoin();
      return HttpResponse.json({ message: "Invitation accepted" });
    }),
    http.post("*/api/invitations/by-id/inv-northwind/decline", () => {
      onJoin();
      return HttpResponse.json({ message: "Invitation declined" });
    }),
  );
}

function renderWithAddress(searchParams = "") {
  return render(
    <NuqsTestingAdapter hasMemory searchParams={searchParams}>
      <OnboardingPage />
    </NuqsTestingAdapter>,
  );
}

const VIEW_NORTHWIND = { name: "View the invitation to Northwind" };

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

/** Whether `text` shows on the page from now on, however briefly: every node
 * the page adds is read as it lands, so one taken away again counts too. */
function recordShown(text: string) {
  const shown = { ever: document.body.textContent?.includes(text) ?? false };
  const observer = new MutationObserver((records) => {
    for (const record of records) {
      const nodes =
        record.type === "characterData"
          ? [record.target]
          : Array.from(record.addedNodes);
      if (nodes.some((node) => node.textContent?.includes(text))) {
        shown.ever = true;
      }
    }
  });
  observer.observe(document.body, {
    childList: true,
    subtree: true,
    characterData: true,
  });
  onTestFinished(() => observer.disconnect());
  return shown;
}

beforeEach(() => {
  stored = { progress: null, revision: 0, writerId: null, writeSeq: null };
  completedSteps = [];
  shownPlanSteps.length = 0;
  reportedSteps.length = 0;
  router.replace.mockClear();
  localStorage.clear();
  sessionStorage.clear();
  useOnboardingWizardStore.getState().reset();
  for (const name of [...params.keys()]) params.delete(name);
  useAuthStore.setState({ user, hasLoadedUser: true, isUserLoading: false });
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    http.get("*/api/orgs", () =>
      HttpResponse.json([
        { id: PERSONAL_ORG, name: "Pat", slug: "pat", is_personal: true },
      ]),
    ),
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
  useOrgTeamStore.setState({ activeOrgID: null, isLoaded: true });
  useAuthStore.setState({
    user: null,
    hasLoadedUser: false,
    isUserLoading: true,
  });
});

describe("onboarding for someone a team organization's plan covers", () => {
  it("opens the company's organization before its first step, never shows the plan step or its paywall, and finishes onboarding into Home", async () => {
    serveAccount({ covered: true });
    render(<OnboardingPage />);

    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG);
    await walkToThePlanStepsPlace();
    fireEvent.click(await screen.findByTestId("step-connect-tools"));
    fireEvent.click(await screen.findByTestId("step-preparing"));

    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    expect(completedSteps).toContain(OnboardingStep.ONBOARDING_COMPLETE);
    expect(shownPlanSteps).toEqual([]);
  });

  it("asks a buyer whose team plan waits to create their organization, before any step and never to pay", async () => {
    serveAccount({ covered: false, teamPlanWaiting: true });
    render(<OnboardingPage />);

    expect(
      await screen.findByRole("heading", { name: "Your team plan is ready" }),
    ).toBeDefined();
    expect(screen.queryByTestId("step-team")).toBeNull();
    let created: unknown = null;
    server.use(
      http.post("*/api/orgs", async ({ request }) => {
        created = await request.json();
        serveAccount({ covered: true });
        return HttpResponse.json({
          id: COMPANY_ORG,
          name: "Acme",
          slug: "acme",
          avatar_url: null,
          description: null,
          is_personal: false,
          member_count: 1,
          created_at: "2026-12-22T10:00:00Z",
        });
      }),
    );
    fireEvent.change(screen.getByLabelText("Organization name"), {
      target: { value: "Acme" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create Acme" }));

    await waitFor(() =>
      expect(created).toMatchObject({ name: "Acme", for_team_plan: true }),
    );
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    // Home sends them back to onboarding, now in the covered organization.
    cleanup();
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG);
    expect(shownPlanSteps).toEqual([]);
  });

  it("says what the plan gives, credits too, and whom it was set up for", async () => {
    // A plan's day leaves out the year while it is this one.
    vi.useFakeTimers({
      toFake: ["Date"],
      now: new Date("2026-12-22T17:00:00Z"),
    });
    onTestFinished(() => void vi.useRealTimers());
    serveAccount({ covered: false, teamPlanWaiting: true });
    render(<OnboardingPage />);

    expect(
      await screen.findByText("Set up by AutoGPT for pat@example.com"),
    ).toBeDefined();
    for (const [term, value] of [
      ["Seats", "15, one is yours"],
      ["Last day", "Jun 30, 2027"],
      ["Credits", "$2,500.00, included"],
      ["Owner", "You"],
    ]) {
      const row = screen.getByText(term).parentElement;
      expect(row?.textContent).toContain(value);
    }
    expect(screen.getByText("You can rename it later.")).toBeDefined();
    expect(
      screen.getByRole("link", { name: "Log out" }).getAttribute("href"),
    ).toBe("/logout");

    fireEvent.click(
      screen.getByRole("button", { name: "Create organization" }),
    );
    expect(await screen.findByText("Enter a name.")).toBeDefined();
  });

  it("offers a waiting invitation first, and keeps the welcome open after joining though the plan no longer waits", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    let finish = () => {};
    const creating = new Promise<void>((resolve) => {
      finish = resolve;
    });
    onTestFinished(() => finish());
    serveAccount({ covered: false, teamPlanWaiting: true });
    invite(() => serveAccount({ covered: true }));
    server.use(
      http.post("*/api/orgs", async () => {
        await creating;
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      }),
    );
    renderWithAddress();

    const view = await screen.findByRole("button", VIEW_NORTHWIND);
    fireEvent.change(screen.getByLabelText("Organization name"), {
      target: { value: "Acme" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create Acme" }));
    // Not while their own is being created.
    await waitFor(() => expect(view.hasAttribute("disabled")).toBe(true));
    finish();
    await waitFor(() => expect(view.hasAttribute("disabled")).toBe(false));

    fireEvent.click(view);
    fireEvent.click(
      await screen.findByRole("button", { name: "Join Northwind" }),
    );
    const welcome = { name: "You're in Northwind" };
    expect(await screen.findByRole("dialog", welcome)).toBeDefined();
    const looks = readsOfTheAccount;
    await vi.advanceTimersByTimeAsync(2 * TEAM_PLAN_REFRESH_MS);
    // Back in the tab, and online again.
    onTestFinished(() => focusManager.setFocused(undefined));
    focusManager.setFocused(false);
    focusManager.setFocused(true);
    onlineManager.setOnline(false);
    onlineManager.setOnline(true);
    await vi.advanceTimersByTimeAsync(1_000);
    expect(readsOfTheAccount).toBe(looks);
    expect(screen.getByRole("dialog", welcome)).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG);
  });

  it.each([
    ["changes", " And cakes.", "We bake bread. And cakes."],
    ["empties", null, ""],
  ])(
    "starts from what AutoGPT wrote about the company, which the buyer %s",
    async (_, typed, sent) => {
      serveAccount({
        covered: false,
        teamPlanWaiting: true,
        teamPlanName: "Acme",
        teamPlanAbout: "We bake bread.",
      });
      let created: unknown = null;
      server.use(
        http.post("*/api/orgs", async ({ request }) => {
          created = await request.json();
          return HttpResponse.json({ detail: "Not ready" }, { status: 409 });
        }),
      );
      render(<OnboardingPage />);
      const box = await screen.findByRole<HTMLTextAreaElement>("textbox", {
        name: "About Acme (optional)",
        description: /AutoGPT wrote this when it set up your plan/,
      });
      expect(box.value).toBe("We bake bread.");

      if (typed) await expectTypingKept(box, typed);
      else fireEvent.change(box, { target: { value: "" } });
      fireEvent.click(screen.getByRole("button", { name: "Create Acme" }));

      await waitFor(() =>
        expect(created).toMatchObject({ name: "Acme", description: sent }),
      );
    },
  );

  it("leaves a text written after the form opened to the server, and shows it the next time", async () => {
    serveAccount({
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Acme",
    });
    const sent: unknown[] = [];
    server.use(
      http.post("*/api/orgs", async ({ request }) => {
        sent.push(await request.json());
        serveAccount({
          covered: false,
          teamPlanWaiting: true,
          teamPlanName: "Acme",
          teamPlanAbout: "We bake bread.",
        });
        return HttpResponse.json({ detail: "Not ready" }, { status: 409 });
      }),
    );
    render(<OnboardingPage />);
    const create = await screen.findByRole("button", { name: "Create Acme" });
    const looks = readsOfTheAccount;
    fireEvent.click(create);
    await waitFor(() => expect(readsOfTheAccount).toBeGreaterThan(looks));
    await waitFor(() => expect(create).toHaveProperty("disabled", false));

    fireEvent.click(create);

    await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]).toMatchObject({ description: null });
    expect(screen.queryByText(/AutoGPT wrote this/)).toBeNull();

    await waitFor(() => expect(create).toHaveProperty("disabled", false));
    cleanup();
    render(<OnboardingPage />);
    expect(
      await screen.findByLabelText("About Acme (optional)"),
    ).toHaveProperty("value", "We bake bread.");
    fireEvent.click(screen.getByRole("button", { name: "Create Acme" }));
    await waitFor(() => expect(sent).toHaveLength(3));
    // Untouched, it is still the server's: that may be newer by now.
    expect(sent[2]).toMatchObject({ description: null });
  });

  it("follows the plan while they wait: a new name, a look that fails, then no plan, which lays out the wizard", async () => {
    serveAccount({ covered: false, teamPlanWaiting: true });
    render(
      <>
        <OnboardingPage />
        <Toaster />
      </>,
    );
    fireEvent.change(await screen.findByLabelText("Organization name"), {
      target: { value: "Acme" },
    });
    function refuse(name: string, next: Parameters<typeof serveAccount>[0]) {
      server.use(
        http.post("*/api/orgs", () => {
          serveAccount(next);
          return HttpResponse.json({ detail: "Not ready" }, { status: 409 });
        }),
      );
      fireEvent.click(screen.getByRole("button", { name }));
    }

    refuse("Create Acme", {
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Globex",
    });
    expect(await screen.findByText(PLAN_CHANGED)).toBeDefined();
    const globex = { name: "Create Globex" };
    expect(await screen.findByRole("button", globex)).toBeDefined();
    expect(
      screen.getByText("AutoGPT set this name. You can rename it afterwards."),
    ).toBeDefined();

    const looks = readsOfTheAccount;
    refuse(globex.name, { covered: false, teamPlanWaiting: null });
    await waitFor(() => expect(readsOfTheAccount).toBeGreaterThan(looks));
    await waitFor(() =>
      expect(screen.getByRole("button", globex)).toHaveProperty(
        "disabled",
        false,
      ),
    );

    const refused = "We couldn't create it. Not ready";
    expect(screen.getByText(refused).closest("form")).not.toBeNull();

    refuse(globex.name, { covered: false });
    expect(await screen.findByTestId("step-team")).toBeDefined();
    // The form is gone with its plan, so a message says why.
    expect(
      await screen.findByText(
        "Your team plan was withdrawn while this page was open, so nothing was created. If you didn't expect that, reply to the person you bought it from.",
      ),
    ).toBeDefined();
    expect(screen.queryByText("Your team plan is ready")).toBeNull();
  });

  it("creates nothing on terms they weren't shown: shows the new ones, keeps what was typed, and starts on those", async () => {
    const account = { covered: false, teamPlanWaiting: true };
    const sent: unknown[] = [];
    function answerWith(terms: WaitingPlanTerms | null) {
      server.use(
        http.post("*/api/orgs", async ({ request }) => {
          sent.push(await request.json());
          serveAccount({ ...account, teamPlanTerms: terms });
          return HttpResponse.json(
            { detail: "Changed.", code: "team_plan_changed" },
            { status: 409 },
          );
        }),
      );
    }
    serveAccount(account);
    answerWith({ ...TERMS, seats: 20, version: "changed" });
    render(<OnboardingPage />);
    fireEvent.change(await screen.findByLabelText("Organization name"), {
      target: { value: "Acme" },
    });
    fireEvent.change(screen.getByLabelText("About Acme (optional)"), {
      target: { value: "We bake bread." },
    });
    expect(screen.getByText("15, one is yours")).toBeDefined();
    const create = screen.getByRole("button", { name: "Create Acme" });
    fireEvent.click(create);

    const note = await screen.findByText(PLAN_CHANGED);
    expect(
      within(create.closest("form")!).getByText("Seats").parentElement
        ?.textContent,
    ).toBe("Seats20, one is yours · was 15");
    expect(screen.getAllByText(/^· was /)).toHaveLength(1);
    // Right above the button, and there until it is created.
    expect(
      note.compareDocumentPosition(create) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    fireEvent.change(screen.getByLabelText("About Acme (optional)"), {
      target: { value: "We bake bread." },
    });
    expect(screen.getByText(PLAN_CHANGED)).toBeDefined();

    // They can't be read any more: nothing is sent until they can be seen.
    answerWith(null);
    await waitFor(() => expect(create).toHaveProperty("disabled", false));
    fireEvent.click(create);
    await screen.findByText(/^The plan and seats are set up/);
    expect(await screen.findByText(NO_TERMS)).toBeDefined();
    const looks = readsOfTheAccount;
    await waitFor(() => expect(create).toHaveProperty("disabled", false));
    fireEvent.click(create);
    await waitFor(() => expect(readsOfTheAccount).toBeGreaterThan(looks));
    await waitFor(() => expect(create).toHaveProperty("disabled", false));
    expect(screen.getByText(NO_TERMS)).toBeDefined();
    expect(sent).toHaveLength(2);

    // There again: this press shows them, the next one starts on them.
    serveAccount({
      ...account,
      teamPlanTerms: { ...TERMS, seats: 25, version: "there again" },
    });
    fireEvent.click(create);
    expect(await screen.findByText("25, one is yours")).toBeDefined();
    expect(await screen.findByText(CHECK_TERMS)).toBeDefined();
    await waitFor(() => expect(create).toHaveProperty("disabled", false));
    expect(sent).toHaveLength(2);
    fireEvent.click(create);
    await waitFor(() => expect(sent).toHaveLength(3));

    const typed = {
      name: "Acme",
      description: "We bake bread.",
      for_team_plan: true,
    };
    expect(sent).toMatchObject([
      { ...typed, team_plan_version: "as-shown" },
      { ...typed, team_plan_version: "changed" },
      { ...typed, team_plan_version: "there again" },
    ]);
  });

  it("shows what changed when another plan is read before they press, and starts on that", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    const account = {
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Acme",
    };
    serveAccount(account);
    const sent: unknown[] = [];
    server.use(
      http.post("*/api/orgs", async ({ request }) => {
        sent.push(await request.json());
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      }),
    );
    render(<OnboardingPage />);
    const create = await screen.findByRole("button", { name: "Create Acme" });
    expect(screen.queryByText(PLAN_CHANGED_MEANWHILE)).toBeNull();

    for (const seats of [12, 10]) {
      serveAccount({
        ...account,
        teamPlanTerms: { ...TERMS, seats, version: `with ${seats}` },
      });
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
      const now = await screen.findByText(`${seats}, one is yours`);
      // They never agreed to the one between.
      expect(now.textContent).toBe(`${seats}, one is yours · was 15`);
      expect(screen.getByText(PLAN_CHANGED_MEANWHILE)).toBeDefined();
    }
    fireEvent.change(screen.getByLabelText("About Acme (optional)"), {
      target: { value: "We bake bread." },
    });
    expect(screen.getByText(PLAN_CHANGED_MEANWHILE)).toBeDefined();

    fireEvent.click(create);
    expect(await screen.findByText(/^We couldn't create it/)).toBeDefined();
    expect(sent).toMatchObject([{ team_plan_version: "with 10" }]);
    expect(screen.queryByText(PLAN_CHANGED_MEANWHILE)).toBeNull();
    expect(screen.queryByText(/^· was /)).toBeNull();
  });

  it("asks for no check of terms it couldn't read again", async () => {
    serveAccount({
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Acme",
    });
    server.use(
      http.post("*/api/orgs", () => {
        server.use(
          http.get("*/api/orgs/default", () =>
            HttpResponse.json({ detail: "Away" }, { status: 400 }),
          ),
        );
        return HttpResponse.json(
          { detail: "Changed.", code: "team_plan_changed" },
          { status: 409 },
        );
      }),
    );
    render(<OnboardingPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Create Acme" }));
    expect(
      await screen.findByText("We couldn't create it. Changed."),
    ).toBeDefined();
    expect(screen.queryByText(CHECK_TERMS)).toBeNull();
  });

  it("asks to press again when the plan was saved anew and reads the same", async () => {
    serveAccount({
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Acme",
    });
    server.use(
      http.post("*/api/orgs", () =>
        HttpResponse.json(
          { detail: "Changed.", code: "team_plan_changed" },
          { status: 409 },
        ),
      ),
    );
    render(<OnboardingPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Create Acme" }));
    expect(await screen.findByText(CHECK_TERMS)).toBeDefined();
    expect(screen.queryByText(/^We couldn't create it/)).toBeNull();
  });

  it("no longer says the plan changed once the next try fails for another reason", async () => {
    const account = {
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Acme",
    };
    serveAccount(account);
    server.use(
      http.post("*/api/orgs", () => {
        serveAccount({ ...account, teamPlanTerms: { ...TERMS, seats: 20 } });
        return HttpResponse.json(
          { detail: "Changed.", code: "team_plan_changed" },
          { status: 409 },
        );
      }),
    );
    render(<OnboardingPage />);
    const create = await screen.findByRole("button", { name: "Create Acme" });
    fireEvent.click(create);
    await screen.findByText(PLAN_CHANGED);

    server.use(
      http.post("*/api/orgs", () =>
        HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    await waitFor(() => expect(create).toHaveProperty("disabled", false));
    fireEvent.click(create);
    expect(await screen.findByText(/^We couldn't create it/)).toBeDefined();
    expect(screen.queryByText(PLAN_CHANGED)).toBeNull();
    expect(screen.queryByText(/^· was /)).toBeNull();
  });

  it("says nothing of a refusal again once they typed past it, though the plan gets a name", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    serveAccount({ covered: false, teamPlanWaiting: true });
    server.use(
      http.post("*/api/orgs", () =>
        HttpResponse.json({ detail: "Not ready" }, { status: 409 }),
      ),
    );
    render(<OnboardingPage />);
    const name = await screen.findByLabelText("Organization name");
    fireEvent.change(name, { target: { value: "Acme" } });
    fireEvent.click(screen.getByRole("button", { name: "Create Acme" }));
    const refused = "We couldn't create it. Not ready";
    await screen.findByText(refused);
    fireEvent.change(name, { target: { value: "Acme Inc" } });
    await waitFor(() => expect(screen.queryByText(refused)).toBeNull());

    serveAccount({
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Globex",
    });
    await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
    expect(
      await screen.findByRole("button", { name: "Create Globex" }),
    ).toBeDefined();
    expect(screen.queryByText(refused)).toBeNull();
  });

  it("shows a team plan set up during onboarding in place of the personal checkout, and cuts no step before it short", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    const ready = { name: "Your team plan is ready" };
    serveAccount({ covered: false, teamPlanWaiting: null });
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-team")).toBeDefined();

    serveAccount({ covered: false, teamPlanWaiting: true });
    const looks = readsOfTheAccount;
    await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
    await waitFor(() => expect(readsOfTheAccount).toBeGreaterThan(looks));
    await walkToThePlanStepsPlace();
    expect(await screen.findByRole("heading", ready)).toBeDefined();
  });

  it("follows a team plan that is set up, then canceled, while they are at the personal checkout", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    stoppedAtThePlanStep();
    serveAccount({ covered: false });
    render(<OnboardingPage />);
    expect(await screen.findByTestId("step-subscription")).toBeDefined();

    serveAccount({
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Acme",
    });
    await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
    expect(
      await screen.findByRole("button", { name: "Create Acme" }),
    ).toBeDefined();
    expect(screen.queryByTestId("step-subscription")).toBeNull();

    serveAccount({ covered: false });
    await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG);
  });

  it("shows no personal checkout while the organization of a plan that came up there is being created", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    let finish = () => {};
    const creating = new Promise<void>((resolve) => {
      finish = resolve;
    });
    onTestFinished(() => finish());
    stoppedAtThePlanStep();
    serveAccount({ covered: false });
    server.use(
      http.post("*/api/orgs", async () => {
        await creating;
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      }),
    );
    render(<OnboardingPage />);
    await screen.findByTestId("step-subscription");
    serveAccount({
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Acme",
    });
    await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
    const create = await screen.findByRole("button", { name: "Create Acme" });
    fireEvent.click(create);
    await waitFor(() => expect(create).toHaveProperty("disabled", true));

    serveAccount({ covered: false });
    const looks = readsOfTheAccount;
    await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
    await waitFor(() => expect(readsOfTheAccount).toBeGreaterThan(looks));
    await vi.advanceTimersByTimeAsync(1_000);
    expect(screen.queryByTestId("step-subscription")).toBeNull();
    expect(create.isConnected).toBe(true);

    finish();
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
  });

  it("goes on in the organization they joined beside a plan that came up at the personal checkout, never back to that", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    stoppedAtThePlanStep();
    serveAccount({ covered: false });
    invite(() => serveAccount({ covered: true }));
    renderWithAddress();
    expect(await screen.findByTestId("step-subscription")).toBeDefined();

    serveAccount({ covered: false, teamPlanWaiting: true });
    await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
    fireEvent.click(await screen.findByRole("button", VIEW_NORTHWIND));
    fireEvent.click(
      await screen.findByRole("button", { name: "Join Northwind" }),
    );
    await screen.findByRole("dialog", { name: "You're in Northwind" });
    shownPlanSteps.length = 0;
    fireEvent.click(screen.getByRole("button", { name: "Close" }));

    expect(await screen.findByTestId("step-connect-tools")).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG);
    expect(shownPlanSteps).toEqual([]);
  });

  it("leaves an open invitation alone when their progress comes late", async () => {
    let answer = () => {};
    const late = new Promise<void>((resolve) => {
      answer = resolve;
    });
    onTestFinished(() => answer());
    serveAccount({ covered: false, teamPlanWaiting: true });
    invite(() => {});
    let isAsked = false;
    server.use(
      http.get("*/api/onboarding", async () => {
        isAsked = true;
        await late;
      }),
    );
    renderWithAddress();
    fireEvent.click(await screen.findByRole("button", VIEW_NORTHWIND));
    await screen.findByRole("dialog", { name: "Join Northwind?" });
    await waitFor(() => expect(isAsked).toBe(true));

    answer();
    await waitFor(() =>
      expect(useOnboardingWizardStore.getState().userID).toBe(user.id),
    );
    // The page reports the step right after it would write it.
    await waitFor(() => expect(reportedSteps).not.toEqual([]));
    expect(router.replace).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Not now" }));
    await waitFor(() => expect(router.replace).toHaveBeenCalled());
  });

  it("creates nothing until it is known whether the address opens an invitation over the form", async () => {
    let answer = () => {};
    const late = new Promise<void>((resolve) => {
      answer = resolve;
    });
    onTestFinished(() => answer());
    serveAccount({
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Acme",
    });
    invite(() => {});
    server.use(
      getGetV2ListPendingInvitationsForCurrentUserMockHandler(async () => {
        await late;
        return [];
      }),
    );
    renderWithAddress("?invitation=inv-northwind");
    const create = await screen.findByRole("button", { name: "Create Acme" });
    expect(create).toHaveProperty("disabled", true);

    answer();
    await waitFor(() => expect(create).toHaveProperty("disabled", false));
  });

  it("keeps the form when nobody can tell whether the organization was created, until they join another one", async () => {
    serveAccount({
      covered: false,
      teamPlanWaiting: true,
      teamPlanName: "Acme",
    });
    invite(() => serveAccount({ covered: true }));
    server.use(
      http.post("*/api/orgs", () => {
        serveAccount({ covered: false });
        server.use(
          http.get("*/api/orgs", () =>
            HttpResponse.json({ detail: "Down" }, { status: 500 }),
          ),
        );
        return HttpResponse.json({ detail: "Not ready" }, { status: 409 });
      }),
    );
    renderWithAddress();
    fireEvent.click(await screen.findByRole("button", { name: "Create Acme" }));
    expect(
      await screen.findByText(
        "We couldn't check whether your organization was created. Check your connection and try again.",
      ),
    ).toBeDefined();
    expect(screen.queryByTestId("step-team")).toBeNull();

    fireEvent.click(await screen.findByRole("button", VIEW_NORTHWIND));
    fireEvent.click(
      await screen.findByRole("button", { name: "Join Northwind" }),
    );
    await screen.findByRole("dialog", { name: "You're in Northwind" });
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(await screen.findByTestId("step-team")).toBeDefined();
  });

  it("asks for no invitations while the address names none", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    onTestFinished(() => void vi.unstubAllEnvs());
    let isAsked = false;
    server.use(
      getGetV2ListPendingInvitationsForCurrentUserMockHandler(() => {
        isAsked = true;
        return [];
      }),
    );
    serveAccount({ covered: false });
    renderWithAddress();
    await walkToThePlanStepsPlace();
    await screen.findByTestId("step-subscription");
    expect(isAsked).toBe(false);
  });

  it("goes on when the page is loaded again on the welcome, whose address names an answered invitation", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    stoppedAtThePlanStep();
    serveAccount({ covered: false });
    invite(() => {}, []);
    renderWithAddress("?invitation=inv-northwind");
    expect(await screen.findByTestId("step-subscription")).toBeDefined();
    await waitFor(() =>
      expect(router.replace).toHaveBeenCalledWith(
        "/onboarding?step=subscription",
        { scroll: false },
      ),
    );

    serveAccount({ covered: false, teamPlanWaiting: true });
    await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
    expect(
      await screen.findByRole("heading", { name: "Your team plan is ready" }),
    ).toBeDefined();
  });

  it.each([
    ["a step of its own", ""],
    ["the step they are on", "step=subscription&"],
  ])(
    "takes an invitation that waits out of the address in the wizard, which opens none, beside %s",
    async (_, step) => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      onTestFinished(() => void vi.useRealTimers());
      onTestFinished(() => void router.replace.mockReset());
      function AddressBar() {
        const [address, setAddress] = useState(
          `?${step}invitation=inv-northwind`,
        );
        router.replace.mockImplementation((href: string) =>
          setAddress(href.replace("/onboarding", "")),
        );
        for (const name of [...params.keys()]) params.delete(name);
        new URLSearchParams(address).forEach((value, name) =>
          params.set(name, value),
        );
        return (
          <NuqsTestingAdapter hasMemory searchParams={address}>
            <span>{address}</span>
            <OnboardingPage />
          </NuqsTestingAdapter>
        );
      }
      stoppedAtThePlanStep();
      serveAccount({ covered: false });
      invite(() => {});
      render(<AddressBar />);
      expect(await screen.findByTestId("step-subscription")).toBeDefined();
      expect(await screen.findByText("?step=subscription")).toBeDefined();

      serveAccount({ covered: false, teamPlanWaiting: true });
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
      expect(
        await screen.findByRole("heading", { name: "Your team plan is ready" }),
      ).toBeDefined();
    },
  );

  it.each([
    [
      "comes back",
      () => HttpResponse.json({ detail: "Away" }, { status: 400 }),
    ],
    [
      "can say so",
      () =>
        HttpResponse.json(
          getGetV2GetPersonalOrganizationContextResponseMock({
            id: PERSONAL_ORG,
            is_personal: true,
            covering_org_id: null,
            team_plan_ready: null,
            team_plan_waiting: null,
            team_plan_terms: null,
          }),
        ),
    ],
  ])(
    "keeps the page after joining until a look at who covers them %s",
    async (_, answer) => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      onTestFinished(() => void vi.useRealTimers());
      stoppedAtThePlanStep();
      serveAccount({ covered: false });
      let failed = 0;
      invite(() =>
        server.use(
          http.get("*/api/orgs/default", () => {
            failed += 1;
            return answer();
          }),
        ),
      );
      renderWithAddress();
      await screen.findByTestId("step-subscription");
      serveAccount({ covered: false, teamPlanWaiting: true });
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
      fireEvent.click(await screen.findByRole("button", VIEW_NORTHWIND));
      fireEvent.click(
        await screen.findByRole("button", { name: "Join Northwind" }),
      );
      await screen.findByRole("dialog", { name: "You're in Northwind" });
      shownPlanSteps.length = 0;
      fireEvent.click(screen.getByRole("button", { name: "Close" }));
      await waitFor(() => expect(failed).toBeGreaterThan(0));
      await vi.advanceTimersByTimeAsync(1_000);
      expect(
        screen.getByRole("heading", { name: "Your team plan is ready" }),
      ).toBeDefined();

      serveAccount({ covered: true });
      await vi.advanceTimersByTimeAsync(TEAM_PLAN_REFRESH_MS);
      expect(await screen.findByTestId("step-connect-tools")).toBeDefined();
      expect(shownPlanSteps).toEqual([]);
    },
  );

  it("asks about the next invitation from the start, after one was declined", async () => {
    serveAccount({ covered: false, teamPlanWaiting: true });
    const waiting = [NORTHWIND];
    invite(
      () =>
        waiting.splice(0, 1, {
          ...NORTHWIND,
          id: "inv-globex",
          org_name: "Globex",
        }),
      waiting,
    );
    renderWithAddress();
    fireEvent.click(await screen.findByRole("button", VIEW_NORTHWIND));
    fireEvent.click(
      await screen.findByRole("button", { name: "Decline instead" }),
    );
    fireEvent.click(await screen.findByRole("button", { name: "Decline" }));

    fireEvent.click(
      await screen.findByRole("button", {
        name: "View the invitation to Globex",
      }),
    );
    expect(
      await screen.findByRole("button", { name: "Join Globex" }),
    ).toBeDefined();
  });

  it("takes someone who stopped at the paywall before past it, to connecting their tools", async () => {
    stoppedAtThePlanStep();
    serveAccount({ covered: true });
    render(<OnboardingPage />);

    expect(await screen.findByTestId("step-connect-tools")).toBeDefined();
    expect(shownPlanSteps).toEqual([]);
  });

  it("back from a checkout they started before the company covered them, goes straight to its first step, not the wait for that payment", async () => {
    params.set("subscription", "success");
    serveAccount({ covered: true });
    const wait = recordShown("Confirming your subscription…");
    render(<OnboardingPage />);

    expect(await screen.findByTestId("step-team")).toBeDefined();
    expect(wait.ever).toBe(false);
  });
});

describe("onboarding for the same person without a team plan", () => {
  it("shows the plan step with its paywall after the brain dump, in their personal organization, and nothing past it", async () => {
    serveAccount({ covered: false });
    render(<OnboardingPage />);

    await walkToThePlanStepsPlace();

    const step = await screen.findByTestId("step-subscription");
    expect(step.dataset.paywall).toBe("true");
    expect(screen.queryByTestId("step-connect-tools")).toBeNull();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG);
  });

  it("keeps someone who stopped at the paywall there", async () => {
    stoppedAtThePlanStep();
    serveAccount({ covered: false });
    render(<OnboardingPage />);

    const step = await screen.findByTestId("step-subscription");
    expect(step.dataset.paywall).toBe("true");
    expect(screen.queryByTestId("step-connect-tools")).toBeNull();
    expect(completedSteps).toEqual([]);
  });
});

describe("onboarding as the app loads it", () => {
  // The organizations the server lists, on a browser with the personal one
  // saved and nothing open yet. The workspace opens the saved one first; the
  // covering organization's answer comes back after it, as a page load's
  // own reads do, so opening the company is a switch.
  function serveTheWorkspace() {
    const org = (id: string, isPersonal: boolean) => ({
      id,
      name: isPersonal ? "Pat" : "Acme",
      slug: id,
      is_personal: isPersonal,
      avatar_url: null,
      member_count: isPersonal ? 1 : 4,
    });
    const team = (orgID: string) => ({
      id: `${orgID}-general`,
      org_id: orgID,
      is_default: true,
      is_member: true,
      name: "General",
      slug: "general",
      join_policy: "OPEN",
    });
    let reads = 0;
    server.use(
      http.get("*/api/orgs/default", async () => {
        reads += 1;
        if (reads === 1) {
          await vi.waitFor(
            () =>
              expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG),
            { timeout: 5_000 },
          );
        }
        return HttpResponse.json({
          ...org(PERSONAL_ORG, true),
          default_team: team(PERSONAL_ORG),
          can_create_organization: true,
          covering_org_id: COMPANY_ORG,
        });
      }),
      http.get("*/api/orgs", () =>
        HttpResponse.json([org(PERSONAL_ORG, true), org(COMPANY_ORG, false)]),
      ),
      http.get("*/api/orgs/:orgID/workspaces", ({ params: path }) =>
        HttpResponse.json([team(String(path.orgID))]),
      ),
    );
    storage.set(Key.ACTIVE_ORG, PERSONAL_ORG);
    useOrgTeamStore.setState({ activeOrgID: null, isLoaded: false });
  }

  it("opens the company's organization under the wizard, which switches the workspace and remounts the page, and still lays out its first step", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    onTestFinished(() => {
      getQueryClient().clear();
      vi.unstubAllEnvs();
    });
    serveAccount({ covered: true });
    serveTheWorkspace();

    renderTheApp(
      <Providers>
        <OnboardingPage />
      </Providers>,
    );

    // A switch, the reset of every query and a remount on a slow runner.
    expect(
      await screen.findByTestId("step-team", {}, { timeout: 10_000 }),
    ).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG);
    expect(useOrgTeamStore.getState().switchCount).toBe(1);
    expect(storage.get(Key.ACTIVE_ORG)).toBe(COMPANY_ORG);
    expect(shownPlanSteps).toEqual([]);
  });
});

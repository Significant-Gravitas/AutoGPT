import { http, HttpResponse } from "msw";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { server } from "@/mocks/mock-server";
import { environment } from "@/services/environment";
import { restoreFromBackForwardCache } from "@/tests/integrations/back-forward-cache";
import {
  installGtagShim,
  removeGtagShim,
} from "@/tests/integrations/gtag-shim";
import {
  PAYWALL_LAST_STEPS,
  type Step,
  useOnboardingWizardStore,
} from "../../store";
import { ONBOARDING_PLANS } from "../SubscriptionStep/helpers";
import { PlanTrialStep } from "../SubscriptionStep/PlanTrialStep";
import { getGetBrainDumpPlanMockHandler200 } from "@/app/api/__generated__/endpoints/brain-dump/brain-dump.msw";
import type { PlanResponse } from "@/app/api/__generated__/models/planResponse";

vi.mock("@posthog/react", () => ({
  usePostHog: () => undefined,
}));

const posthogJS = vi.hoisted(() => ({
  __loaded: true,
  is_capturing: () => true,
  capture: vi.fn((event: string) => ({ event })),
}));
vi.mock("posthog-js", () => ({ default: posthogJS }));

// Stripe's cancel URL brings the user back to this step with
// `subscription=cancelled`; every other test lands on a plain URL.
const mockSearchParams = vi.hoisted(() => ({
  current: new URLSearchParams(),
}));
vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useSearchParams: () => mockSearchParams.current,
    useRouter: () => ({
      push: vi.fn(),
      replace: vi.fn(),
      prefetch: vi.fn(),
      back: vi.fn(),
      forward: vi.fn(),
      refresh: vi.fn(),
    }),
    usePathname: () => "/onboarding",
    useParams: () => ({}),
  };
});

const PLAN_STEP = PAYWALL_LAST_STEPS.subscription as Step;
const PREPARING_STEP = PAYWALL_LAST_STEPS.preparing;

const readyPlan: PlanResponse = {
  ready: true,
  source: "fallback",
  skipped_dump: false,
  heard: null,
  team: [{ template_id: "maria", name: "Maria", role: "Assistant" }],
  tasks: [
    {
      id: "task-1",
      title: "Draft this week's update",
      prompt: "Draft this week's update",
      expert_template_id: "maria",
    },
  ],
};

afterEach(() => {
  // Not at the end of each test body: an assertion that throws above would
  // leak the shim, the location stub and NEXT_PUBLIC_GOOGLE_ADS_ID into every
  // later test here.
  restoreLocation();
  removeGtagShim();
  vi.unstubAllEnvs();
  mockSearchParams.current = new URLSearchParams();
});

beforeEach(() => {
  posthogJS.capture.mockClear();
  sessionStorage.clear();
  useOnboardingWizardStore.getState().reset();
  useOnboardingWizardStore.getState().setSteps(PAYWALL_LAST_STEPS);
  // The plan step is the last interactive step, before Preparing.
  useOnboardingWizardStore.getState().goToStep(PLAN_STEP);
  // Default tests to cloud mode so they exercise the Stripe Checkout path.
  // The local-bypass test below opts back into LOCAL.
  vi.spyOn(environment, "isLocal").mockReturnValue(false);
  server.use(getGetBrainDumpPlanMockHandler200(readyPlan));
});

const originalLocation = window.location;

// The success path hands off to Stripe via window.location.href; jsdom tears
// the environment down on a real navigation, so swap in a plain object.
function stubLocation() {
  const location = { origin: "http://localhost", href: "http://localhost/" };
  Object.defineProperty(window, "location", {
    configurable: true,
    writable: true,
    value: location,
  });
  return location;
}

function restoreLocation() {
  Object.defineProperty(window, "location", {
    configurable: true,
    writable: true,
    value: originalLocation,
  });
}

describe("onboarding plans", () => {
  test("highlights no plan", () => {
    const pro = ONBOARDING_PLANS.find((plan) => plan.key === "PRO");
    const max = ONBOARDING_PLANS.find((plan) => plan.key === "MAX");

    expect(pro).toMatchObject({
      highlighted: false,
      badge: null,
      buttonVariant: "primary",
    });
    expect(max).toMatchObject({
      highlighted: false,
      badge: null,
      buttonVariant: "primary",
    });
  });
});

describe("PlanTrialStep with a paywall and no trial", () => {
  test("offers one Pro checkout beside the plan, with no Max or Team plan and no billing toggle", async () => {
    render(<PlanTrialStep hasPaywall />);
    expect(
      screen.getByRole("region", { name: "Start with Pro" }),
    ).toBeDefined();
    expect(screen.getByText("Pro plan")).toBeDefined();
    expect(
      screen.getByRole("heading", { level: 1, name: "Start with Pro" }),
    ).toBeDefined();
    expect(checkoutButton()).toBeDefined();
    expect(screen.getByText("Secure checkout by Stripe")).toBeDefined();
    expect(
      screen.getByRole("heading", {
        level: 2,
        name: "Here's what your team does first",
      }),
    ).toBeDefined();
    // The plan's team joins when the user subscribes, not when a trial starts.
    expect(
      await screen.findByText(
        "Maria joins your team when you subscribe. Nothing runs until you pick a task.",
      ),
    ).toBeDefined();
    expect(screen.queryByText(/\bMax\b/)).toBeNull();
    expect(screen.queryByText(/\bTeam\b/)).toBeNull();
    expect(screen.queryByRole("button", { name: /billing/i })).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Start my free trial" }),
    ).toBeNull();
  });

  test("defaults to monthly billing and shows the monthly Pro price plus tax", () => {
    render(<PlanTrialStep hasPaywall />);
    expect(useOnboardingWizardStore.getState().selectedBilling).toBe("monthly");
    expect(
      screen.getByText(
        "$50 a month, plus any applicable tax. No contract, and you can cancel any time in Settings.",
      ),
    ).toBeDefined();
    const timeline = within(
      screen.getByRole("list", { name: "How your plan works" }),
    );
    expect(
      timeline.getByText(
        "You pay $50, plus any applicable tax. Full access starts straight away.",
      ),
    ).toBeDefined();
    expect(
      timeline.getByText("$50 a month until you cancel in Settings."),
    ).toBeDefined();
  });

  test("bills yearly for a yearly cycle the user picked", () => {
    useOnboardingWizardStore.getState().setSelectedBilling("yearly");

    render(<PlanTrialStep hasPaywall />);

    expect(
      screen.getByText(/^You pay \$510, plus any applicable tax\./),
    ).toBeDefined();
    expect(
      screen.getByText("$510 a year until you cancel in Settings."),
    ).toBeDefined();
  });

  // Saved progress from the retired pricing experiment can carry a yearly
  // default the user never picked.
  test("stays monthly for a yearly cycle the user did not pick", () => {
    useOnboardingWizardStore.setState({ selectedBilling: "yearly" });

    render(<PlanTrialStep hasPaywall />);

    expect(
      screen.getByText(
        "$50 a month, plus any applicable tax. No contract, and you can cancel any time in Settings.",
      ),
    ).toBeDefined();
  });

  test("selecting Pro persists selectedPlan and returns to Preparing on success, the plan step on cancel", async () => {
    let capturedTierBody: {
      tier?: string;
      success_url?: string;
      cancel_url?: string;
    } | null = null;
    let profileCalled = false;

    server.use(
      http.post("*/api/internal/onboarding/profile", () => {
        profileCalled = true;
        return HttpResponse.json({}, { status: 200 });
      }),
      http.post("*/api/internal/credits/subscription", async ({ request }) => {
        capturedTierBody = (await request.json()) as typeof capturedTierBody;
        // Return null url so the hook doesn't try to navigate window.location
        // (would tear down the test environment).
        return HttpResponse.json({ url: null });
      }),
    );

    render(<PlanTrialStep hasPaywall />);
    fireEvent.click(checkoutButton());

    await waitFor(() => {
      expect(capturedTierBody).not.toBeNull();
    });

    expect(useOnboardingWizardStore.getState().selectedPlan).toBe("PRO");
    expect(capturedTierBody!.tier).toBe("PRO");
    // Checkout returns to semantic steps so optional layout changes are safe.
    expect(capturedTierBody!.success_url).toContain(
      "/onboarding?step=preparing&subscription=success",
    );
    expect(capturedTierBody!.cancel_url).toContain(
      "/onboarding?step=subscription&subscription=cancelled",
    );
    // Stripe fills {CHECKOUT_SESSION_ID}; plan and cycle let the return page
    // report the subscription value to Google Ads.
    expect(capturedTierBody!.success_url).toContain(
      "&session_id={CHECKOUT_SESSION_ID}&plan=PRO&cycle=monthly",
    );
    // Answers have already been collected; Preparing submits the final profile.
    expect(profileCalled).toBe(false);
  });

  test("reports begin_checkout with the plan price to Google Ads before redirecting", async () => {
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_ADS_ID", "AW-123");
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_ADS_CONVERSION_LABELS", "begin_checkout=BC");
    const gtagCalls = installGtagShim();
    const location = stubLocation();
    server.use(
      http.post("*/api/internal/credits/subscription", () =>
        HttpResponse.json({ url: "https://checkout.stripe.com/pay/cs_test" }),
      ),
    );

    render(<PlanTrialStep hasPaywall />);
    fireEvent.click(checkoutButton());

    await waitFor(() => {
      expect(gtagCalls).toContainEqual([
        "event",
        "conversion",
        {
          send_to: "AW-123/BC",
          value: 50,
          currency: "USD",
          event_callback: expect.any(Function),
        },
      ]);
    });
    await waitFor(() =>
      expect(location.href).toBe("https://checkout.stripe.com/pay/cs_test"),
    );
  });

  test("stays busy while Stripe loads, and is usable again after Back restores the page", async () => {
    const location = stubLocation();
    let posts = 0;
    server.use(
      http.post("*/api/internal/credits/subscription", () => {
        posts += 1;
        return HttpResponse.json({
          url: "https://checkout.stripe.com/pay/cs_test",
        });
      }),
    );

    render(<PlanTrialStep hasPaywall />);
    const pro = checkoutButton();
    fireEvent.click(pro);
    await waitFor(() =>
      expect(location.href).toBe("https://checkout.stripe.com/pay/cs_test"),
    );
    expect(pro.hasAttribute("disabled")).toBe(true);
    fireEvent.click(pro);
    expect(posts).toBe(1);

    restoreFromBackForwardCache();

    expect(pro.hasAttribute("disabled")).toBe(false);
    fireEvent.click(pro);
    await waitFor(() => expect(posts).toBe(2));
  });

  test.each(["https://checkout.stripe.com/pay/old_account", null])(
    "ignores an old account's checkout response with URL %s",
    async (url) => {
      const location = stubLocation();
      let resolveResponse: (() => void) | undefined;
      const pending = new Promise<void>((resolve) => {
        resolveResponse = resolve;
      });
      const received = vi.fn();
      server.use(
        http.post("*/api/internal/credits/subscription", async () => {
          received();
          await pending;
          return HttpResponse.json({ url });
        }),
      );
      useOnboardingWizardStore.setState({ userID: "previous-user" });
      render(<PlanTrialStep hasPaywall />);
      fireEvent.click(checkoutButton());
      await waitFor(() => expect(received).toHaveBeenCalledOnce());
      act(() => {
        useOnboardingWizardStore.setState({
          userID: "next-user",
          currentStep: 1,
        });
        resolveResponse?.();
      });
      await waitFor(() =>
        expect(checkoutButton().hasAttribute("disabled")).toBe(false),
      );
      expect(location.href).toBe("http://localhost/");
      expect(useOnboardingWizardStore.getState().currentStep).toBe(1);
    },
  );

  test("reports no begin_checkout when Stripe returns no Checkout URL", async () => {
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_ADS_ID", "AW-123");
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_ADS_CONVERSION_LABELS", "begin_checkout=BC");
    const gtagCalls = installGtagShim();
    // The backend modified the subscription in place — no Checkout ever
    // started, so counting it would inflate the funnel.
    server.use(
      http.post("*/api/internal/credits/subscription", () =>
        HttpResponse.json({ url: null }),
      ),
    );

    render(<PlanTrialStep hasPaywall />);
    fireEvent.click(checkoutButton());

    await waitFor(() => {
      expect(useOnboardingWizardStore.getState().currentStep).toBe(
        PREPARING_STEP,
      );
    });
    expect(gtagCalls.filter((call) => call[1] === "conversion")).toEqual([]);
  });

  test("reports the paywall view once and the picked plan to PostHog", async () => {
    let capturedTierBody: { surface?: string } | null = null;
    server.use(
      http.post("*/api/internal/credits/subscription", async ({ request }) => {
        capturedTierBody = (await request.json()) as typeof capturedTierBody;
        return HttpResponse.json({ url: null });
      }),
    );

    render(<PlanTrialStep hasPaywall />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Continue to checkout" }),
    );

    await waitFor(() => {
      expect(capturedTierBody).not.toBeNull();
    });
    // The backend reads `surface` for its checkout_started event.
    expect(capturedTierBody!.surface).toBe("onboarding");
    expect(eventsNamed("paywall_viewed")).toEqual([
      ["paywall_viewed", { surface: "onboarding" }],
    ]);
    expect(eventsNamed("plan_selected")).toEqual([
      [
        "plan_selected",
        {
          subscription_tier: "PRO",
          billing_cycle: "monthly",
          surface: "onboarding",
        },
      ],
    ]);
  });

  test("reports the paywall view once per tab, even when the step mounts again", async () => {
    const first = render(<PlanTrialStep hasPaywall />);
    await waitFor(() =>
      expect(eventsNamed("paywall_viewed")).toEqual([
        ["paywall_viewed", { surface: "onboarding" }],
      ]),
    );
    first.unmount();

    render(<PlanTrialStep hasPaywall />);
    expect(await screen.findByText("Draft this week's update")).toBeDefined();
    expect(eventsNamed("paywall_viewed")).toHaveLength(1);
    // A plain visit is not a return from Stripe.
    expect(eventsNamed("checkout_abandoned")).toEqual([]);
  });

  test("reports checkout_abandoned when Stripe sends the user back without paying", async () => {
    mockSearchParams.current = new URLSearchParams({
      step: "subscription",
      subscription: "cancelled",
    });

    render(<PlanTrialStep hasPaywall />);

    await waitFor(() =>
      expect(eventsNamed("checkout_abandoned")).toEqual([
        [
          "checkout_abandoned",
          { checkout_kind: "subscription", surface: "onboarding" },
        ],
      ]),
    );
    expect(eventsNamed("paywall_viewed")).toHaveLength(1);
    expect(checkoutButton().hasAttribute("disabled")).toBe(false);
  });

  test("local dev: continuing skips Stripe and advances to the next step", async () => {
    vi.spyOn(environment, "isLocal").mockReturnValue(true);

    let stripeCalled = false;
    let profileCalledSync = false;
    server.use(
      http.post("*/api/internal/credits/subscription", () => {
        stripeCalled = true;
        return HttpResponse.json({ url: null });
      }),
      http.post("*/api/internal/onboarding/profile", () => {
        profileCalledSync = true;
        return HttpResponse.json({}, { status: 200 });
      }),
    );

    render(<PlanTrialStep hasPaywall />);
    fireEvent.click(checkoutButton());

    await waitFor(() => {
      expect(useOnboardingWizardStore.getState().selectedPlan).toBe("PRO");
    });
    // Local short-circuit: no Stripe Checkout, no profile POST (the Preparing
    // step handles submission via useOnboardingPage). Advances from the
    // plan step to Preparing.
    expect(stripeCalled).toBe(false);
    expect(profileCalledSync).toBe(false);
    expect(useOnboardingWizardStore.getState().currentStep).toBe(
      PREPARING_STEP,
    );
  });

  test("keeps the checkout button locked while the request is in flight", async () => {
    useOnboardingWizardStore.getState().setRole("Engineer");

    let posts = 0;
    let resolveTier: (value: unknown) => void = () => undefined;
    server.use(
      http.post("*/api/internal/onboarding/profile", () =>
        HttpResponse.json({}, { status: 200 }),
      ),
      http.post("*/api/internal/credits/subscription", () => {
        posts += 1;
        return new Promise((resolve) => {
          resolveTier = () => resolve(HttpResponse.json({ url: null }));
        });
      }),
    );

    render(<PlanTrialStep hasPaywall />);
    const button = checkoutButton();
    fireEvent.click(button);

    await waitFor(() => {
      expect(button.hasAttribute("disabled")).toBe(true);
    });
    fireEvent.click(button);
    await waitFor(() => expect(posts).toBe(1));
    expect(useOnboardingWizardStore.getState().selectedPlan).toBe("PRO");

    resolveTier(null);
    await waitFor(() => {
      expect(useOnboardingWizardStore.getState().currentStep).toBe(
        PREPARING_STEP,
      );
    });
    expect(posts).toBe(1);
  });
});

function checkoutButton() {
  return screen.getByRole("button", { name: "Continue to checkout" });
}

function eventsNamed(name: string) {
  return posthogJS.capture.mock.calls.filter(([event]) => event === name);
}

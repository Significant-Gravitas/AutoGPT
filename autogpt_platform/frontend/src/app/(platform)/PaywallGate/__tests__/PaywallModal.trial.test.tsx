import {
  getGetTrialsGetTrialStatusMockHandler200,
  getPostTrialsStartTrialCheckoutMockHandler200,
} from "@/app/api/__generated__/endpoints/trials/trials.msw";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import {
  setTrialUser,
  trialOffer,
  trialResponse,
} from "@/tests/integrations/trial-fixtures";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

const mockUseGetSubscriptionStatus = vi.fn();
const mockUseUpdateSubscriptionTier = vi.fn();
vi.mock("@/app/api/__generated__/endpoints/credits/credits", () => ({
  useGetSubscriptionStatus: (opts: unknown) =>
    mockUseGetSubscriptionStatus(opts),
  useUpdateSubscriptionTier: () => mockUseUpdateSubscriptionTier(),
}));

const posthog = vi.hoisted(() => ({ capture: vi.fn() }));
vi.mock("@posthog/react", () => ({
  usePostHog: () => posthog,
}));

// Radix portals don't render under happy-dom; keep the dialog tree inline.
function MockDialog({ children }: { children: React.ReactNode }) {
  return <div role="dialog">{children}</div>;
}
function MockDialogContent({ children }: { children: React.ReactNode }) {
  return <div>{children}</div>;
}
function MockDialogFooter({ children }: { children: React.ReactNode }) {
  return <div>{children}</div>;
}
MockDialog.Content = MockDialogContent;
MockDialog.Footer = MockDialogFooter;
vi.mock("@/components/molecules/Dialog/Dialog", () => ({
  Dialog: MockDialog,
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    validateSession: vi.fn().mockResolvedValue(true),
    isLoggedIn: true,
  }),
}));

vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => "/build",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

import { PaywallModal } from "../PaywallModal";

const originalLocation = window.location;
let checkoutLocation = {
  origin: "https://app.test",
  href: "https://app.test/build",
  assign: vi.fn(),
};

function setSubscription(tierCosts: Record<string, number>) {
  mockUseGetSubscriptionStatus.mockReturnValue({
    data: { tier: "NO_TIER", tier_costs: tierCosts },
    isLoading: false,
    isFetching: false,
    refetch: vi.fn(),
  });
  mockUseUpdateSubscriptionTier.mockReturnValue({
    mutateAsync: vi.fn().mockResolvedValue({ status: 200, data: { url: "" } }),
    isPending: false,
  });
}

function eligible(offer = trialOffer) {
  return trialResponse({ eligible: true, active: false, status: null, offer });
}

// The backend's EMAIL_NOT_VERIFIED_DETAIL, as its 428 carries it.
const VERIFY_REFUSAL = {
  message: "Failed to process POST /api/credits/trial",
  detail: "Verify your email address to continue.",
  hint: "Adjust the request and retry.",
};

beforeEach(() => {
  setTrialUser();
  posthog.capture.mockClear();
  setSubscription({ PRO: 5000, MAX: 32000 });
  checkoutLocation = {
    origin: "https://app.test",
    href: "https://app.test/build",
    assign: vi.fn(),
  };
  Object.defineProperty(window, "location", {
    configurable: true,
    writable: true,
    value: checkoutLocation,
  });
});

afterEach(() => {
  setTrialUser(null);
  Object.defineProperty(window, "location", {
    configurable: true,
    writable: true,
    value: originalLocation,
  });
  vi.restoreAllMocks();
});

test.each([
  ["PRO", "Pro"],
  ["MAX", "Max"],
] as const)(
  "starts the %s trial from the paywall and returns to billing",
  async (tier, name) => {
    server.use(
      getGetTrialsGetTrialStatusMockHandler200(
        eligible({ ...trialOffer, tier }),
      ),
    );
    const requestBody = vi.fn();
    server.use(
      getPostTrialsStartTrialCheckoutMockHandler200(async ({ request }) => {
        requestBody(await request.json());
        return { url: "https://checkout.stripe.com/trial" };
      }),
    );

    render(<PaywallModal />);

    const card = within(
      await screen.findByRole("region", { name: `${name} plan` }),
    );
    fireEvent.click(
      await card.findByRole("button", { name: "Start 7-day trial" }),
    );

    await waitFor(() =>
      expect(checkoutLocation.assign).toHaveBeenCalledWith(
        "https://checkout.stripe.com/trial",
      ),
    );
    // The paywall gates every non-exempt route, so Stripe returns the user to
    // /settings/billing, which confirms the trial. By then the enrollment has
    // set a real tier and the gate has lifted.
    expect(requestBody).toHaveBeenCalledExactlyOnceWith({
      offer_token: trialOffer.token,
      return_to: "billing",
    });
    // The backend sends checkout_started (checkout_kind: trial) once the
    // Checkout session exists, so the browser sends no checkout event.
    expect(posthog.capture).not.toHaveBeenCalledWith(
      "subscription_trial_checkout_started",
      expect.anything(),
    );
  },
);

test("reports the offer impression against the billing surface", async () => {
  server.use(getGetTrialsGetTrialStatusMockHandler200(eligible()));

  render(<PaywallModal />);

  await screen.findByRole("button", { name: "Start 7-day trial" });
  expect(posthog.capture).toHaveBeenCalledWith(
    "trial_offer_viewed",
    expect.objectContaining({ surface: "billing" }),
  );
});

test("labels paid signup Start Max", async () => {
  server.use(getGetTrialsGetTrialStatusMockHandler200(eligible()));

  render(<PaywallModal />);

  const max = within(await screen.findByRole("region", { name: "Max plan" }));
  expect(max.getByRole("button", { name: "Start Max" })).toBeDefined();
});

test("leaves the paid CTAs alone when the user is not eligible", async () => {
  server.use(
    getGetTrialsGetTrialStatusMockHandler200(
      trialResponse({ eligible: false, converted: true }),
    ),
  );

  render(<PaywallModal />);

  const pro = within(await screen.findByRole("region", { name: "Pro plan" }));
  expect(pro.getByRole("button", { name: "Start Pro" })).toBeDefined();
  expect(screen.queryByRole("button", { name: /Start .*trial/ })).toBeNull();
});

test("leaves the paid CTAs alone when the trial status fails to load", async () => {
  server.use(
    http.get("*/api/credits/trial", () =>
      HttpResponse.json({ detail: "boom" }, { status: 500 }),
    ),
  );

  render(<PaywallModal />);

  const pro = within(await screen.findByRole("region", { name: "Pro plan" }));
  expect(pro.getByRole("button", { name: "Start Pro" })).toBeDefined();
  expect(screen.queryByRole("button", { name: /Start .*trial/ })).toBeNull();
});

test("hides an offer for a tier the backend isn't pricing on this paywall", async () => {
  // LD can hide MAX from /credits/subscription while a MAX trial offer is
  // still live — the trial CTA would have no card to sit on.
  setSubscription({ PRO: 5000 });
  server.use(
    getGetTrialsGetTrialStatusMockHandler200(
      eligible({ ...trialOffer, tier: "MAX" }),
    ),
  );

  render(<PaywallModal />);

  const pro = within(await screen.findByRole("region", { name: "Pro plan" }));
  expect(pro.getByRole("button", { name: "Start Pro" })).toBeDefined();
  expect(screen.queryByRole("button", { name: /Start .*trial/ })).toBeNull();
});

test("offers to switch billing cycle when the trial is priced on the other one", async () => {
  server.use(
    getGetTrialsGetTrialStatusMockHandler200(
      eligible({ ...trialOffer, billing_cycle: "yearly" }),
    ),
  );

  render(<PaywallModal />);

  const pro = within(await screen.findByRole("region", { name: "Pro plan" }));
  const swap = await pro.findByRole("button", {
    name: "Try Pro for 7 days instead",
  });
  fireEvent.click(swap);

  expect(
    await pro.findByRole("button", { name: "Start 7-day trial" }),
  ).toBeDefined();
});

test("a plan checkout keeps the trial button disabled until the page leaves", async () => {
  const updateTier = vi.fn().mockResolvedValue({
    status: 200,
    data: { url: "https://checkout.stripe.com/pay/cs_plan" },
  });
  mockUseUpdateSubscriptionTier.mockReturnValue({
    mutateAsync: updateTier,
    isPending: false,
  });
  const trialCheckout = vi.fn(() => ({
    url: "https://checkout.stripe.com/trial",
  }));
  server.use(
    getGetTrialsGetTrialStatusMockHandler200(eligible()),
    getPostTrialsStartTrialCheckoutMockHandler200(trialCheckout),
  );

  render(<PaywallModal />);

  const max = within(await screen.findByRole("region", { name: "Max plan" }));
  fireEvent.click(max.getByRole("button", { name: "Start Max" }));
  await waitFor(() =>
    expect(checkoutLocation.href).toBe(
      "https://checkout.stripe.com/pay/cs_plan",
    ),
  );

  const trial = screen.getByRole("button", { name: "Start 7-day trial" });
  expect(trial.hasAttribute("disabled")).toBe(true);
  fireEvent.click(trial);
  expect(trialCheckout).not.toHaveBeenCalled();
  expect(checkoutLocation.assign).not.toHaveBeenCalled();
  expect(updateTier).toHaveBeenCalledOnce();
});

test("a trial checkout keeps the plan buttons disabled until the page leaves", async () => {
  const updateTier = vi.fn();
  mockUseUpdateSubscriptionTier.mockReturnValue({
    mutateAsync: updateTier,
    isPending: false,
  });
  server.use(
    getGetTrialsGetTrialStatusMockHandler200(eligible()),
    getPostTrialsStartTrialCheckoutMockHandler200({
      url: "https://checkout.stripe.com/trial",
    }),
  );

  render(<PaywallModal />);

  fireEvent.click(
    await screen.findByRole("button", { name: "Start 7-day trial" }),
  );
  await waitFor(() =>
    expect(checkoutLocation.assign).toHaveBeenCalledWith(
      "https://checkout.stripe.com/trial",
    ),
  );

  const max = within(screen.getByRole("region", { name: "Max plan" }));
  const plan = max.getByRole("button", { name: "Start Max" });
  expect(plan.hasAttribute("disabled")).toBe(true);
  fireEvent.click(plan);
  expect(updateTier).not.toHaveBeenCalled();
});

test("offers a new verification link when the trial needs a proven address", async () => {
  server.use(
    getGetTrialsGetTrialStatusMockHandler200(eligible()),
    http.post("*/api/credits/trial", () =>
      HttpResponse.json(VERIFY_REFUSAL, { status: 428 }),
    ),
  );

  render(<PaywallModal />);
  const card = within(await screen.findByRole("region", { name: "Pro plan" }));
  fireEvent.click(
    await card.findByRole("button", { name: "Start 7-day trial" }),
  );

  expect(
    await card.findByRole("button", { name: "Resend verification email" }),
  ).toBeDefined();
  expect(card.getAllByText(VERIFY_REFUSAL.detail)).toHaveLength(1);
  expect(checkoutLocation.assign).not.toHaveBeenCalled();
});

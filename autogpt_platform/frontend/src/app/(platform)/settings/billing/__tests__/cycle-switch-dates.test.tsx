import { getGetV2GetCopilotUsageMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import type { SubscriptionStatusResponse } from "@/app/api/__generated__/models/subscriptionStatusResponse";
import { resetCheckoutRedirect } from "@/hooks/useCheckoutRedirect";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import {
  setTrialUser,
  trialResponse,
} from "@/tests/integrations/trial-fixtures";
import { fireEvent } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from "vitest";
import SettingsBillingPage from "../page";

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
  useBillingStatus: () => ({ isBillingEnabled: true, isResolved: true }),
}));

const toast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", async (importActual) => ({
  ...(await importActual<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast,
}));

const PERIOD_END = new Date(2027, 0, 22, 12).getTime() / 1000;

// Only the date is pinned: requests and renders keep their real timers.
function openOn(today: Date, plan: Partial<SubscriptionStatusResponse>) {
  vi.useFakeTimers({ toFake: ["Date"], now: today });
  server.use(
    http.get("*/api/credits/subscription", () =>
      HttpResponse.json({
        tier: "MAX",
        monthly_cost: 32000,
        billing_cycle: "monthly",
        tier_costs: { PRO: 5000, MAX: 32000 },
        tier_costs_yearly: { PRO: 51000, MAX: 326400 },
        proration_credit_cents: 0,
        has_active_stripe_subscription: true,
        current_period_end: PERIOD_END,
        ...plan,
      }),
    ),
    http.get("*/api/credits/trial", () =>
      HttpResponse.json(trialResponse({ active: false, converted: true })),
    ),
    http.get("*/api/credits/invoices", () => HttpResponse.json([])),
    getGetV2GetCopilotUsageMockHandler200({
      tier: "MAX",
      daily: null,
      weekly: null,
      reset_cost: 0,
    }),
  );
  render(<SettingsBillingPage />);
}

async function press(cycle: "Yearly" | "Monthly") {
  fireEvent.click(
    await screen.findByRole("radio", { name: new RegExp(`^${cycle}`) }),
  );
  return within(await screen.findByRole("dialog"));
}

beforeEach(() => {
  toast.mockReset();
  setTrialUser();
});

afterEach(() => {
  vi.useRealTimers();
  setTrialUser(null);
});

it.each([
  ["an active monthly plan", {}],
  [
    "a downgrade scheduled, which the switch cancels",
    {
      pending_tier: "PRO",
      pending_tier_effective_at: new Date(PERIOD_END * 1000),
    },
  ],
  [
    "a plan with no subscription behind it, which goes to Checkout",
    { has_active_stripe_subscription: false, current_period_end: null },
  ],
] satisfies [string, Partial<SubscriptionStatusResponse>][])(
  "switching to yearly renews a year from today, with %s",
  async (_from, plan) => {
    openOn(new Date(2026, 11, 23, 12), plan);

    const dialog = await press("Yearly");

    expect(dialog.getByText("$3,264.00/year on Dec 23, 2027.")).toBeDefined();
    expect(dialog.queryByText(/Jan 22, 2027|this period/)).toBeNull();
  },
);

it("renews on Feb 28 after a switch on a leap day, as Stripe does", async () => {
  openOn(new Date(2028, 1, 29, 12), {});

  const dialog = await press("Yearly");

  expect(dialog.getByText("$3,264.00/year on Feb 28, 2029.")).toBeDefined();
});

it("switching to monthly waits for the end of the year paid for", async () => {
  openOn(new Date(2026, 11, 23, 12), { billing_cycle: "yearly" });

  const dialog = await press("Monthly");

  expect(
    dialog.getByText("Switches to monthly billing on Jan 22, 2027."),
  ).toBeDefined();
  expect(dialog.getByText("No charge today.")).toBeDefined();
});

const NO_SUBSCRIPTION = {
  has_active_stripe_subscription: false,
  current_period_end: null,
};

// The server reports no subscription both when there is none and when Stripe
// can't be read, so the dialogs have to be true either way.
const PAYS_TODAY =
  "You pay today, less credit for any paid time you have left. If Checkout opens, it shows the exact amount first.";
const ONLY_IF_CERTAIN = /prorated|No charge today|\$0\.00/;

it("doesn't show a paid plan as free when its price couldn't be read", async () => {
  openOn(new Date(2026, 11, 23, 12), { monthly_cost: 0 });

  expect(await screen.findByText(/^Price unavailable/)).toBeDefined();
  expect(screen.queryByText(/\$0\.00 \/ month/)).toBeNull();
});

async function pressButton(name: string) {
  fireEvent.click(await screen.findByRole("button", { name }));
  return within(await screen.findByRole("dialog"));
}

it.each([
  ["the price known", {}, "$3,264.00/year on Dec 23, 2027."],
  [
    "no prices at all",
    { tier_costs: {}, tier_costs_yearly: {} },
    "Renews on Dec 23, 2027.",
  ],
  ["no yearly price", { tier_costs_yearly: {} }, "Renews on Dec 23, 2027."],
  [
    "a yearly price that couldn't be read",
    { tier_costs_yearly: { PRO: 0, MAX: 0 } },
    "Renews on Dec 23, 2027.",
  ],
] satisfies [string, Partial<SubscriptionStatusResponse>, string][])(
  "a switch to yearly without a known subscription says you pay today, with %s",
  async (_price, prices, renews) => {
    openOn(new Date(2026, 11, 23, 12), { ...NO_SUBSCRIPTION, ...prices });

    const dialog = await press("Yearly");

    expect(dialog.getByText(PAYS_TODAY)).toBeDefined();
    expect(dialog.getByText(renews)).toBeDefined();
    expect(dialog.queryByText(ONLY_IF_CERTAIN)).toBeNull();
  },
);

it.each([
  ["", { PRO: 5000, MAX: 32000 }, " at $50.00 per month"],
  [" and leaves out a price it doesn't have", { MAX: 32000 }, ""],
  [" and leaves out a price that couldn't be read", { PRO: 0, MAX: 0 }, ""],
])(
  "a downgrade without a known subscription covers both ways it can go%s",
  async (_and, tier_costs, price) => {
    openOn(new Date(2026, 11, 23, 12), { ...NO_SUBSCRIPTION, tier_costs });

    const dialog = await pressButton("Downgrade to Pro");

    expect(
      dialog.getByText(
        `If you have no subscription yet, this opens Checkout for Pro${price}. Otherwise you keep Max until the end of the period you've paid for, then switch to Pro.`,
      ),
    ).toBeDefined();
    expect(dialog.queryByText(ONLY_IF_CERTAIN)).toBeNull();
  },
);

it.each([
  ["", { PRO: 5000, MAX: 32000 }, true],
  [" and leaves out a price that couldn't be read", { PRO: 0, MAX: 0 }, false],
])(
  "an upgrade without a known subscription says you pay today%s",
  async (_and, tier_costs, hasPrice) => {
    openOn(new Date(2026, 11, 23, 12), {
      ...NO_SUBSCRIPTION,
      tier: "PRO",
      tier_costs,
    });

    const dialog = await pressButton("Upgrade to Max");

    expect(dialog.getByText(new RegExp(`^${PAYS_TODAY}`))).toBeDefined();
    expect(dialog.queryAllByText(/\$320\.00/).length > 0).toBe(hasPrice);
    expect(dialog.queryByText(ONLY_IF_CERTAIN)).toBeNull();
  },
);

it("gives the renewal date when only the yearly price is known", async () => {
  openOn(new Date(2026, 11, 23, 12), { tier_costs: {} });

  const dialog = await press("Yearly");

  expect(
    dialog.getByText("Renews at $3,264.00/year on Dec 23, 2027."),
  ).toBeDefined();
});

const CHECKOUT_URL = "https://checkout.stripe.com/c/pay/cs_test_yearly";

/** Confirms the switch to yearly, which the server answers with `url`. */
async function switchToYearly(url: string) {
  server.use(
    http.post("*/api/credits/subscription", () => HttpResponse.json({ url })),
  );
  const dialog = await press("Yearly");
  fireEvent.click(dialog.getByRole("button", { name: "Switch to Yearly" }));
}

it("goes to Checkout without claiming a prorated charge when no subscription is behind the plan", async () => {
  const left = vi.fn();
  const { location } = window;
  Object.defineProperty(window, "location", {
    configurable: true,
    value: new Proxy(location, {
      get: (target, key) => {
        const value = Reflect.get(target, key);
        return typeof value === "function" ? value.bind(target) : value;
      },
      set: (_target, key, value) => {
        left(key, value);
        return true;
      },
    }),
  });
  onTestFinished(() => {
    Object.defineProperty(window, "location", {
      configurable: true,
      value: location,
    });
    resetCheckoutRedirect();
  });
  openOn(new Date(2026, 11, 23, 12), NO_SUBSCRIPTION);

  await switchToYearly(CHECKOUT_URL);

  await waitFor(() => expect(left).toHaveBeenCalledWith("href", CHECKOUT_URL));
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  expect(toast).not.toHaveBeenCalled();
});

it("says the prorated difference is charged once a subscription was changed", async () => {
  openOn(new Date(2026, 11, 23, 12), {});

  await switchToYearly("");

  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({
      title: "Switched to yearly billing",
      description: "Stripe will charge the prorated difference today.",
    }),
  );
});

import { getGetV2GetCopilotUsageMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import type { SubscriptionStatusResponse } from "@/app/api/__generated__/models/subscriptionStatusResponse";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";
import {
  setTrialUser,
  trialResponse,
} from "@/tests/integrations/trial-fixtures";
import { fireEvent } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import SettingsBillingPage from "../page";

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
  useBillingStatus: () => ({ isBillingEnabled: true, isResolved: true }),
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

beforeEach(() => setTrialUser());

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

it("says Checkout charges the full year when no subscription is behind the plan", async () => {
  openOn(new Date(2026, 11, 23, 12), NO_SUBSCRIPTION);

  const dialog = await press("Yearly");

  expect(dialog.getByText("Charged at Checkout:")).toBeDefined();
  expect(dialog.getByText("$3,264.00 for the full year.")).toBeDefined();
  expect(dialog.queryByText(/prorated/)).toBeNull();
});

it("says a downgrade opens Checkout when no subscription is behind the plan", async () => {
  openOn(new Date(2026, 11, 23, 12), NO_SUBSCRIPTION);

  fireEvent.click(
    await screen.findByRole("button", { name: "Downgrade to Pro" }),
  );
  const dialog = within(await screen.findByRole("dialog"));

  expect(
    dialog.getByText(
      "This opens Checkout for Pro at $50.00 per month. You keep Max until you've paid.",
    ),
  ).toBeDefined();
  expect(dialog.queryByText(/No charge today/)).toBeNull();
});

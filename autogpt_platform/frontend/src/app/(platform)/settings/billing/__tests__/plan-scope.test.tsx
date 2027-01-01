import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  act,
  fireEvent,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import {
  closeOrgBilling,
  openOrgBilling,
  planForMember,
  SAM,
} from "./org-billing-fixtures";

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
  useBillingStatus: () => ({ isBillingEnabled: true, isResolved: true }),
}));

const personalPlanAsked = vi.fn();
// What would sell someone a personal plan.
const PERSONAL_OFFER =
  /start (7-day|pro|max)|upgrade|pick a plan|choose a plan|no active subscription|\$50/i;

afterEach(() => {
  closeOrgBilling();
  personalPlanAsked.mockClear();
});

function openWith(
  organizations: Partial<ReturnType<typeof useOrgTeamStore.getState>>,
  auth: Partial<ReturnType<typeof useAuthStore.getState>> = {},
) {
  openOrgBilling({
    viewer: SAM,
    plan: planForMember(),
    beforeRender: () => {
      useOrgTeamStore.setState(organizations);
      useAuthStore.setState(auth);
    },
    handlers: [
      http.get("*/api/credits/subscription", () =>
        HttpResponse.json({
          tier: "PRO",
          monthly_cost: 5000,
          tier_costs: { PRO: 5000, MAX: 32000 },
          has_active_stripe_subscription: true,
          status: "active",
        }),
      ),
      http.get("*/api/credits/trial", () =>
        HttpResponse.json({ eligible: true, active: false, converted: false }),
      ),
      http.get("*/api/credits/manage", () => HttpResponse.json({ url: null })),
      // Only the personal plan's tab lists invoices.
      http.get("*/api/credits/invoices", () => {
        personalPlanAsked();
        return HttpResponse.json([]);
      }),
    ],
  });
}

const NOTHING_OPEN = { activeOrgID: null, orgs: [], isLoaded: false };

describe("Whose billing the page shows", () => {
  it("is the person's own, with its upgrade, in their own place", async () => {
    openWith({ activeOrgID: PERSONAL.id });

    expect(
      await screen.findByRole("heading", { name: "Billing & usage" }),
    ).toBeDefined();
    expect(await screen.findByText(/\$50\.00 \/ month/)).toBeDefined();
    await waitFor(() => expect(personalPlanAsked).toHaveBeenCalled());
    expect(
      await screen.findByRole("button", { name: "Upgrade to Max" }),
    ).toBeDefined();
  });

  it("is nobody's when the organizations can't load, until they load on a retry", async () => {
    openWith({ ...NOTHING_OPEN, isLoaded: true });

    const retry = await screen.findByRole("button", { name: "Try Again" });
    expect(screen.queryByRole("tab")).toBeNull();
    expect(personalPlanAsked).not.toHaveBeenCalled();

    const { lookupRetries } = useOrgTeamStore.getState();
    fireEvent.click(retry);

    expect(useOrgTeamStore.getState().lookupRetries).toBe(lookupRetries + 1);
    expect(
      await screen.findByRole("tab", { name: "Subscription" }),
    ).toBeDefined();
    expect(document.body.textContent).not.toMatch(PERSONAL_OFFER);
  });

  it("shows no credits tab of a personal account while the organizations load", async () => {
    openWith(NOTHING_OPEN);
    await userEvent
      .setup()
      .click(await screen.findByRole("tab", { name: "Automation Credits" }));
    await waitFor(() =>
      expect(document.querySelector('[data-slot="skeleton"]')).not.toBeNull(),
    );
    expect(screen.queryByText(/balance|auto-refill/i)).toBeNull();

    act(() =>
      useOrgTeamStore.setState({
        activeOrgID: PERSONAL.id,
        orgs: [PERSONAL, ACME],
        isLoaded: true,
      }),
    );
    expect((await screen.findAllByText(/balance/i)).length).toBeGreaterThan(0);
  });

  it.each([
    ["sign-in is", { user: null, isUserLoading: true }],
    ["the organizations are", {}],
  ])(
    "asks for and shows no personal plan while %s still loading",
    async (_what, auth) => {
      openWith(NOTHING_OPEN, auth);
      // In the plan's place, until whose plan counts is known.
      await waitFor(() =>
        expect(document.querySelector('[data-slot="skeleton"]')).not.toBeNull(),
      );
      expect(personalPlanAsked).not.toHaveBeenCalled();
      expect(screen.queryByText("Your plan")).toBeNull();

      act(() => {
        useAuthStore.setState({
          user: { id: SAM.user_id, email: SAM.email } as NonNullable<
            ReturnType<typeof useAuthStore.getState>["user"]
          >,
          isUserLoading: false,
        });
        useOrgTeamStore.setState({
          activeOrgID: ACME.id,
          orgs: [PERSONAL, ACME],
          isLoaded: true,
        });
      });

      expect(
        await screen.findByRole("region", { name: "Your allowance" }),
      ).toBeDefined();
      expect(personalPlanAsked).not.toHaveBeenCalled();
    },
  );
});

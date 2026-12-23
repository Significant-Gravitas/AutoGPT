import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";

import { getGetV2GetOrganizationPlanMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import SettingsBillingPage from "../page";

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
  useBillingStatus: () => ({ isBillingEnabled: true, isResolved: true }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useSearchParams: () => new URLSearchParams(),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/settings/billing",
  useParams: () => ({}),
}));

const personalPlanAsked = vi.fn();
const { initialize } = useAuthStore.getState();

const LAST_DAY_ENDS = new Date("2099-04-01T00:00:00Z");
const ENDED_AT = new Date("2020-12-16T00:00:00Z");
// What would sell someone a personal plan.
const PERSONAL_OFFER =
  /start (7-day|pro|max)|upgrade|pick a plan|choose a plan|no active subscription|\$50/i;

function planOf(overrides: Partial<OrgPlanResponse>): OrgPlanResponse {
  return {
    org_id: ACME.id,
    state: "active",
    tier: "BUSINESS",
    ends_at: null,
    full_access_until: null,
    seats: null,
    seats_in_use: null,
    owner_name: "Dana",
    can_renew: false,
    ...overrides,
  };
}

// As the server answers an owner, admin or billing manager, and a member.
const FOR_RENEWERS = planOf({
  can_renew: true,
  seats: 6,
  seats_in_use: 5,
  ends_at: LAST_DAY_ENDS,
  full_access_until: LAST_DAY_ENDS,
});
const FOR_MEMBERS = planOf({});

// The person's own plan: none for most, Pro for an owner who bought one.
function openBilling(
  plan: OrgPlanResponse,
  {
    active = ACME,
    ownTier = "NO_TIER",
    isLoaded = true,
    planFails = false,
    isUserLoading = false,
  } = {},
) {
  useAuthStore.setState({
    user: isUserLoading
      ? null
      : ({ id: "user-1", email: "me@acme.test" } as User),
    isUserLoading,
    // Start-up would look for a session, find none and sign the person out.
    initialize: async () => {},
  });
  useOrgTeamStore.setState({
    activeOrgID: isLoaded ? active.id : null,
    orgs: isLoaded ? [PERSONAL, ACME] : [],
    isLoaded,
  });
  server.use(
    getGetV2GetOrganizationPlanMockHandler(plan),
    http.get("*/api/credits/subscription", () => {
      return HttpResponse.json({
        tier: ownTier,
        monthly_cost: ownTier === "PRO" ? 5000 : 0,
        tier_costs: { PRO: 5000, MAX: 32000 },
        has_active_stripe_subscription: ownTier === "PRO",
        status: "active",
      });
    }),
    http.get("*/api/credits/trial", () =>
      HttpResponse.json({ eligible: true, active: false, converted: false }),
    ),
    http.get("*/api/chat/usage", () =>
      HttpResponse.json({
        tier: plan.tier ?? "NO_TIER",
        daily: { percent_used: 12, resets_at: "2099-01-01T00:00:00Z" },
        weekly: { percent_used: 31, resets_at: "2099-01-05T00:00:00Z" },
      }),
    ),
    http.get("*/api/credits/manage", () => HttpResponse.json({ url: null })),
    // Only the personal plan's tab lists invoices.
    http.get("*/api/credits/invoices", () => {
      personalPlanAsked();
      return HttpResponse.json([]);
    }),
  );
  if (planFails)
    server.use(
      http.get("*/api/orgs/:orgId/plan", () =>
        HttpResponse.json({ detail: "down" }, { status: 503 }),
      ),
    );
  render(<SettingsBillingPage />);
}

function teamPlan() {
  return screen.findByRole("region", { name: "Your organization's plan" });
}

afterEach(() => {
  // First, or resetting the stores shows the open page a personal plan.
  cleanup();
  personalPlanAsked.mockClear();
  vi.useRealTimers();
  useAuthStore.setState({ user: null, isUserLoading: false, initialize });
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
});

describe("Billing in a team organization", () => {
  it("shows those who can renew the plan its tier, seats and last day, and how to change it", async () => {
    openBilling(FOR_RENEWERS, { ownTier: "PRO" });

    const plan = within(await teamPlan());
    expect(plan.getByRole("heading", { name: "Team plan" })).toBeDefined();
    expect(plan.getByText("Active")).toBeDefined();
    expect(plan.getByText("5 of 6 taken")).toBeDefined();
    expect(plan.getByText("Mar 31, 2099")).toBeDefined();
    expect(
      plan.getByRole("link", { name: "Contact us" }).getAttribute("href"),
    ).toBe("mailto:sales@agpt.co");
    expect(await screen.findByText("12% used")).toBeDefined();
    expect(document.body.textContent).not.toMatch(PERSONAL_OFFER);
  });

  it("says a plan with no end date has none", async () => {
    openBilling({ ...FOR_RENEWERS, ends_at: null, full_access_until: null });

    expect(within(await teamPlan()).getByText("No end date")).toBeDefined();
  });

  it("tells a member the team pays and who manages the plan, without its seats or last day", async () => {
    openBilling(FOR_MEMBERS);

    const plan = within(await teamPlan());
    expect(plan.getByRole("heading", { name: "Team plan" })).toBeDefined();
    expect(
      plan.getByText(
        "Acme pays for everyone in it, so you don't need a plan of your own here.",
      ),
    ).toBeDefined();
    expect(
      plan.getByText(
        "Your organization's owner (Dana), admins and billing managers look after its plan. Ask one of them about changes to it.",
      ),
    ).toBeDefined();
    expect(plan.queryByText("Seats")).toBeNull();
    expect(plan.queryByText("Last day")).toBeNull();
    expect(plan.queryByRole("link", { name: "Contact us" })).toBeNull();
    expect(await screen.findByText("12% used")).toBeDefined();
    expect(document.body.textContent).not.toMatch(PERSONAL_OFFER);
  });

  const STATES: [string, Partial<OrgPlanResponse>, RegExp, string][] = [
    [
      "no plan",
      { state: "none", tier: null },
      /^Running workflows and chatting on AutoGPT's models need a plan for Acme\..*Chats on your own AI connection don't\.$/,
      "to set one up",
    ],
    [
      "an ended plan",
      { state: "ended", ends_at: ENDED_AT, full_access_until: ENDED_AT },
      /The plan ended on Dec 15, 2020\. Workflows and chats are read-only/,
      "to renew it",
    ],
    [
      "a canceled plan",
      { state: "canceled" },
      /^Acme's plan was canceled\. Running workflows and chatting on AutoGPT's models need a new one\. Chats on your own AI connection don't\.$/,
      "to start a new one",
    ],
  ];

  it.each(STATES)(
    "with %s, says so to a member and whom to ask, and offers no personal plan",
    async (_name, state, message, ask) => {
      openBilling(planOf(state));

      const plan = within(await teamPlan());
      expect(plan.getByText(message)).toBeDefined();
      expect(
        plan.getByText(
          `Your organization's owner (Dana), admins and billing managers look after its plan. Ask one of them ${ask}.`,
        ),
      ).toBeDefined();
      expect(screen.queryByRole("region", { name: "Usage" })).toBeNull();
      expect(document.body.textContent).not.toMatch(PERSONAL_OFFER);
    },
  );

  it.each(STATES)(
    "with %s, tells those who can renew it to contact AutoGPT",
    async (_name, state, message) => {
      openBilling(planOf({ ...state, can_renew: true }));

      const plan = within(await teamPlan());
      expect(plan.getByText(message)).toBeDefined();
      expect(plan.getByRole("link", { name: "Contact us" })).toBeDefined();
      expect(document.body.textContent).not.toMatch(PERSONAL_OFFER);
    },
  );

  it("keeps showing usage through the grace days, with the date full access stops", async () => {
    openBilling(
      planOf({
        state: "grace",
        ends_at: ENDED_AT,
        full_access_until: new Date("2020-12-23T00:00:00Z"),
      }),
    );

    expect(
      within(await teamPlan()).getByText(
        "The plan ended on Dec 15, 2020. Full access until Dec 22, 2020.",
      ),
    ).toBeDefined();
    expect(await screen.findByText("12% used")).toBeDefined();
  });

  it("where the server asks for no plan, says none is needed and blocks nothing", async () => {
    openBilling(planOf({ state: "not_required", tier: null }));

    const plan = within(await teamPlan());
    expect(plan.getByRole("heading", { name: "No plan needed" })).toBeDefined();
    expect(
      plan.getByText(
        "Everyone in Acme can run workflows and chat without a plan on this server.",
      ),
    ).toBeDefined();
    expect(plan.queryByText(/Ask them|Contact us/)).toBeNull();
    expect(await screen.findByText("12% used")).toBeDefined();
    expect(document.body.textContent).not.toMatch(PERSONAL_OFFER);
  });

  it("reads the plan again once full access stops, on a page left open", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.setSystemTime(new Date("2027-01-05T12:00:00Z"));
    const grace = planOf({
      state: "grace",
      ends_at: new Date("2027-01-01T00:00:00Z"),
      full_access_until: new Date("2027-01-05T12:02:00Z"),
    });
    openBilling(grace);
    expect(await screen.findByText(/Full access until/)).toBeDefined();
    server.use(
      getGetV2GetOrganizationPlanMockHandler({ ...grace, state: "ended" }),
    );

    await vi.advanceTimersByTimeAsync(2 * 60_000 + 2_000);

    expect(
      await screen.findByText(/Workflows and chats are read-only/),
    ).toBeDefined();
    expect(screen.queryByText(/Full access until/)).toBeNull();
  });

  it("offers a retry when the plan can't be read, not a personal plan", async () => {
    openBilling(FOR_MEMBERS, { planFails: true });

    expect(
      await screen.findByRole("button", { name: "Try Again" }),
    ).toBeDefined();
    expect(document.body.textContent).not.toMatch(PERSONAL_OFFER);
  });
});

describe("Billing outside a team organization", () => {
  it("still shows the person's own plan and its upgrade", async () => {
    openBilling(FOR_RENEWERS, { active: PERSONAL, ownTier: "PRO" });

    expect(await screen.findByText(/\$50\.00 \/ month/)).toBeDefined();
    await waitFor(() => expect(personalPlanAsked).toHaveBeenCalled());
    expect(
      await screen.findByRole("button", { name: "Upgrade to Max" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("region", { name: "Your organization's plan" }),
    ).toBeNull();
  });

  it("shows no personal plan when the organizations can't load, and loads them again on retry", async () => {
    openBilling(FOR_MEMBERS, { isLoaded: false });
    act(() => useOrgTeamStore.setState({ isLoaded: true }));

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

  it.each([
    ["sign-in is", { isUserLoading: true }],
    ["the organizations are", {}],
  ])(
    "asks for and shows no personal plan while %s still loading",
    async (_what, loading) => {
      openBilling(FOR_MEMBERS, { ...loading, isLoaded: false });
      // In the plan's place, until whose plan counts is known.
      await waitFor(() =>
        expect(document.querySelector('[data-slot="skeleton"]')).not.toBeNull(),
      );

      expect(personalPlanAsked).not.toHaveBeenCalled();
      expect(screen.queryByText("Your plan")).toBeNull();

      act(() => {
        useAuthStore.setState({
          user: { id: "user-1", email: "me@acme.test" } as User,
          isUserLoading: false,
        });
        useOrgTeamStore.setState({
          activeOrgID: ACME.id,
          orgs: [PERSONAL, ACME],
          isLoaded: true,
        });
      });

      expect(await teamPlan()).toBeDefined();
      expect(await screen.findByText("12% used")).toBeDefined();
      expect(personalPlanAsked).not.toHaveBeenCalled();
    },
  );
});

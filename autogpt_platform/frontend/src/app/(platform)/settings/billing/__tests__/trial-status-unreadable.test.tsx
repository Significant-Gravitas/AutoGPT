import { onlineManager } from "@tanstack/react-query";
import { delay, http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { resetClientRequestFailureLog } from "@/app/api/mutators/request-failure-log";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
} from "@/tests/integrations/test-utils";
import {
  setTrialUser,
  trialResponse,
} from "@/tests/integrations/trial-fixtures";
import SettingsBillingPage from "../page";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useSearchParams: () => new URLSearchParams(),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/settings/billing",
  useParams: () => ({}),
}));

// Someone whose trial can't be read may be on one, have one waiting, or owe a
// payment for one, so the page must not sell them a plan until it knows.
const ROUND_TRIP_MS = 100;
const SELLS_A_PLAN =
  /^(start|upgrade|subscribe|choose|get|buy|switch)\b.*\b(pro|max|plan)\b/i;

const NO_TRIAL = trialResponse({
  eligible: false,
  active: false,
  offer: null,
  status: null,
  ends_at: null,
});

const ACME_PLAN: OrgPlanResponse = {
  org_id: ACME.id,
  state: "active",
  tier: "BUSINESS",
  ends_at: null,
  full_access_until: null,
  seats: 6,
  seats_in_use: 5,
  owner_name: "Dana",
  can_renew: true,
};

beforeEach(() => {
  vi.useFakeTimers();
  setTrialUser();
});

afterEach(async () => {
  cleanup();
  onlineManager.setOnline(true);
  await vi.advanceTimersByTimeAsync(ROUND_TRIP_MS);
  vi.useRealTimers();
  setTrialUser(null);
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
  resetClientRequestFailureLog();
});

function answers(
  path: string,
  body: object | null,
  status = 200,
  after = ROUND_TRIP_MS,
) {
  return http.get(`*/api/${path}`, async () => {
    await delay(after);
    return HttpResponse.json(body, { status });
  });
}

const FAILURES = {
  "is refused": () => answers("credits/trial", { detail: "down" }, 500),
  "is unavailable": () => answers("credits/trial", { detail: "down" }, 503),
  "never gets through": () =>
    http.get("*/api/credits/trial", async () => {
      await delay(ROUND_TRIP_MS);
      return HttpResponse.error();
    }),
};

function openBilling(tier: string, organization: typeof ACME = PERSONAL) {
  useOrgTeamStore.setState({
    activeOrgID: organization.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
  server.use(
    answers("platform-config", { payment_enabled: true }),
    answers("credits/subscription", {
      tier,
      monthly_cost: tier === "PRO" ? 5000 : 0,
      has_active_stripe_subscription: tier === "PRO",
      tier_costs: { PRO: 5000, MAX: 32000 },
      tier_multipliers: { PRO: 1, MAX: 8.5 },
    }),
    answers("credits/invoices", []),
    answers("credits/manage", { url: null }),
    answers("orgs/:orgId/plan", ACME_PLAN),
    answers("orgs/:orgId/members", []),
    answers("orgs/:orgId/workspaces", []),
    answers("orgs/:orgId/spend", {
      view: "org",
      total_spent: 0,
      transaction_count: 0,
      teams: [],
    }),
    answers("orgs/:orgId", {
      ...ACME,
      member_count: 5,
      created_at: "2026-03-03T00:00:00Z",
    }),
    answers("chat/usage", {
      tier,
      daily: { percent_used: 12, resets_at: "2099-01-01T00:00:00Z" },
      weekly: { percent_used: 31, resets_at: "2099-01-05T00:00:00Z" },
    }),
  );
  render(<SettingsBillingPage />);
}

function plansForSale() {
  return [...screen.queryAllByRole("button"), ...screen.queryAllByRole("link")]
    .map((control) => control.textContent?.trim() ?? "")
    .filter((name) => SELLS_A_PLAN.test(name));
}

// Lets the page run, and returns what it offered each time that changed.
async function offersWhileRunning(milliseconds = 3_000) {
  const offers = [plansForSale()];
  for (let passed = 0; passed < milliseconds; passed += ROUND_TRIP_MS / 4) {
    await act(() => vi.advanceTimersByTimeAsync(ROUND_TRIP_MS / 4));
    const now = plansForSale();
    if (String(now) !== String(offers.at(-1))) offers.push(now);
  }
  return offers;
}

// Lets the page run, and returns every plan it offered at any moment of it.
async function offeredWhileRunning(milliseconds?: number) {
  return [...new Set((await offersWhileRunning(milliseconds)).flat())];
}

function goOffline() {
  act(() => onlineManager.setOnline(false));
}

function goOnline() {
  act(() => onlineManager.setOnline(true));
}

describe("Billing while the trial's status can't be read", () => {
  it.each(Object.entries(FAILURES))(
    "sells no plan to a person without one when the read %s, and offers to try again",
    async (_how, failing) => {
      server.use(failing());
      openBilling("NO_TIER");

      expect(await offeredWhileRunning()).toEqual([]);
      expect(screen.getByRole("region", { name: "Usage" })).toBeDefined();
      expect(screen.getByRole("button", { name: "Try Again" })).toBeDefined();
    },
  );

  it("sells none while it tries again, and does once it knows there is no trial", async () => {
    server.use(FAILURES["is refused"]());
    openBilling("NO_TIER");
    await offeredWhileRunning();

    fireEvent.click(screen.getByRole("button", { name: "Try Again" }));
    expect(await offeredWhileRunning()).toEqual([]);

    server.use(answers("credits/trial", NO_TRIAL));
    fireEvent.click(screen.getByRole("button", { name: "Try Again" }));
    await offeredWhileRunning();

    expect(plansForSale()).toContain("Start Pro");
    expect(screen.queryByRole("button", { name: "Try Again" })).toBeNull();
  });

  it("sells none when it tries again offline, and does once back online", async () => {
    server.use(FAILURES["is refused"]());
    openBilling("NO_TIER");
    await offeredWhileRunning();

    goOffline();
    fireEvent.click(screen.getByRole("button", { name: "Try Again" }));
    expect(await offeredWhileRunning()).toEqual([]);

    server.use(answers("credits/trial", NO_TRIAL));
    goOnline();
    await offeredWhileRunning();
    expect(plansForSale()).toContain("Start Pro");
  });

  it("offers to try again when the read still fails back online", async () => {
    server.use(FAILURES["is refused"]());
    openBilling("NO_TIER");
    await offeredWhileRunning();
    goOffline();
    fireEvent.click(screen.getByRole("button", { name: "Try Again" }));
    await offeredWhileRunning();

    goOnline();

    expect(await offeredWhileRunning()).toEqual([]);
    expect(screen.getByRole("button", { name: "Try Again" })).toBeDefined();
  });

  it("sells none on a page opened offline until it's back online", async () => {
    server.use(answers("credits/trial", NO_TRIAL));
    goOffline();
    openBilling("NO_TIER");
    expect(await offeredWhileRunning()).toEqual([]);

    goOnline();
    await offeredWhileRunning();

    expect(plansForSale()).toContain("Start Pro");
  });

  it("offers plans once, and keeps them, when a slow read says there is no trial", async () => {
    server.use(answers("credits/trial", NO_TRIAL, 200, 5_000));
    openBilling("NO_TIER");

    expect(await offeredWhileRunning(4_000)).toEqual([]);
    const offers = await offersWhileRunning(4_000);

    expect(offers).toHaveLength(2);
    expect(offers[1]).toContain("Start Pro");
  });

  it("still lets someone who pays for Pro move up to Max", async () => {
    server.use(FAILURES["is refused"]());
    openBilling("PRO");
    await offeredWhileRunning();

    expect(plansForSale()).toContain("Upgrade to Max");
  });

  it("shows an organization its own plan, online or not", async () => {
    server.use(FAILURES["is refused"]());
    openBilling("NO_TIER", ACME);

    expect(await offeredWhileRunning()).toEqual([]);
    expect(
      screen.getByRole("region", { name: "Your organization's plan" }),
    ).toBeDefined();
    expect(screen.getByText("1 of 6 free")).toBeDefined();
    expect(screen.getByRole("button", { name: "Email AutoGPT" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Try Again" })).toBeNull();

    goOffline();
    expect(await offeredWhileRunning()).toEqual([]);
    expect(screen.getByText("1 of 6 free")).toBeDefined();
    goOnline();
    expect(await offeredWhileRunning()).toEqual([]);
    expect(
      screen.queryByText(
        "We had the following error when retrieving trial information:",
      ),
    ).toBeNull();
    expect(screen.queryByRole("region", { name: "AutoGPT trial" })).toBeNull();

    act(() => useOrgTeamStore.setState({ activeOrgID: PERSONAL.id }));

    expect(await offeredWhileRunning()).toEqual([]);
    expect(screen.getByRole("button", { name: "Try Again" })).toBeDefined();
  });
});

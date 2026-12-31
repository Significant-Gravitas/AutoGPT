import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  render,
  screen,
  fireEvent,
  waitFor,
} from "@/tests/integrations/test-utils";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { UsageLimitReachedCard } from "../UsageLimitReachedCard";
import {
  setTrialUser,
  trialOffer,
  trialResponse,
} from "@/tests/integrations/trial-fixtures";
const payments = vi.hoisted(() => ({
  enabled: true,
  isResolved: true,
  isError: false,
  retry: vi.fn(),
}));
const env = vi.hoisted(() => ({ cloud: false }));
vi.mock("@/services/environment", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: { ...actual.environment, isCloud: () => env.cloud },
  };
});
const provider = vi.hoisted(() => ({ use: vi.fn(), continueHere: vi.fn() }));
vi.mock("../../../ProviderLimitDialog/useProviderLimitDialog", () => ({
  useProviderLimitDialog: provider.use,
}));
beforeEach(() =>
  provider.use.mockReturnValue({
    alternative: null,
    continueHere: provider.continueHere,
    isSwitching: false,
  }),
);
vi.mock("@/services/pro-activation/useProActivation", () => ({
  useProActivation: () => ({ start: vi.fn(), isBusy: false, isReady: false }),
}));
vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => true,
}));

vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({
    isPaymentEnabled: payments.enabled,
    isResolved: payments.isResolved,
    isError: payments.isError,
    retry: payments.retry,
  }),
}));
afterEach(() => {
  cleanup();
  setTrialUser(null);
  Object.assign(payments, { enabled: true, isResolved: true, isError: false });
  env.cloud = false;
  payments.retry.mockClear();
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
});
function openAcme() {
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
}
function setup(tier = "PRO", daily = 100, weekly = 40) {
  server.use(
    http.get("*/api/chat/usage", () =>
      HttpResponse.json({
        tier,
        daily: { percent_used: daily, resets_at: "2099-10-07T00:00:00Z" },
        weekly: { percent_used: weekly, resets_at: "2099-10-12T00:00:00Z" },
      }),
    ),
    http.get("*/api/credits/subscription", () =>
      HttpResponse.json({
        tier,
        tier_costs: { PRO: 5000, MAX: 32000 },
        monthly_cost: 5000,
        proration_credit_cents: 0,
      }),
    ),
  );
}
describe("Usage notice", () => {
  it("offers no personal upgrade in a team organization, and says who can ask for more", async () => {
    openAcme();
    setup("PRO");
    render(<UsageLimitReachedCard />);

    expect(
      await screen.findByText(
        "Your organization's plan sets this limit. Its owner, admins and billing managers can ask AutoGPT for more.",
      ),
    ).toBeDefined();
    expect(screen.queryByText(/upgrade|start pro/i)).toBeNull();
    expect(screen.queryByRole("link", { name: /contact/i })).toBeNull();
  });

  it("asks for the organization's plan, not a personal one, where it has none", async () => {
    openAcme();
    setup("NO_TIER");
    render(<UsageLimitReachedCard />);

    expect(
      await screen.findByText("Your organization needs an active plan"),
    ).toBeDefined();
    expect(screen.queryByText(/choose a plan|start pro/i)).toBeNull();
  });

  it("promises no refresh when it can't tell whether a plan is needed, and asks again", async () => {
    Object.assign(payments, { enabled: false, isError: true });
    openAcme();
    setup("NO_TIER");
    render(<UsageLimitReachedCard />);

    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));

    expect(screen.queryByText(/You can continue/)).toBeNull();
    expect(payments.retry).toHaveBeenCalled();
  });

  it("with payments off, says when usage refreshes, not that a plan is needed", async () => {
    payments.enabled = false;
    openAcme();
    setup("NO_TIER");
    render(<UsageLimitReachedCard />);

    expect(await screen.findByText(/^You can continue /)).toBeDefined();
    expect(screen.queryByText(/active plan|organization's plan/i)).toBeNull();
  });

  it("with billing off, gives a team its own note and not the server line", async () => {
    payments.enabled = false;
    openAcme();
    setup("PRO");
    render(<UsageLimitReachedCard />);

    expect(
      await screen.findByText(/^Your organization's plan sets this limit/),
    ).toBeDefined();
    // The team's note already says who to ask, so the server line would repeat it.
    expect(screen.queryByText(/whoever runs this server/)).toBeNull();
  });

  it("with billing off, links nowhere and points at whoever runs the server", async () => {
    payments.enabled = false;
    setup("PRO");
    render(<UsageLimitReachedCard />);

    expect(await screen.findByText("You’ve hit today’s limit")).toBeDefined();
    expect(
      screen.getByText(
        "Ask whoever runs this server if you need a higher limit.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("link", { name: "View usage" })).toBeNull();
    expect(screen.queryByRole("button", { name: /^upgrade/i })).toBeNull();
  });

  it("says nothing about the server while billing can't be read, and still links nowhere", async () => {
    Object.assign(payments, { enabled: false, isError: true });
    setup("PRO");
    render(<UsageLimitReachedCard />);

    expect(await screen.findByText("You’ve hit today’s limit")).toBeDefined();
    expect(screen.queryByText(/whoever runs this server/)).toBeNull();
    expect(screen.queryByRole("link", { name: "View usage" })).toBeNull();
  });

  it("says nothing about the server before billing has answered", async () => {
    Object.assign(payments, { enabled: false, isResolved: false });
    setup("PRO");
    render(<UsageLimitReachedCard />);

    expect(await screen.findByText("You’ve hit today’s limit")).toBeDefined();
    expect(screen.queryByText(/whoever runs this server/)).toBeNull();
    expect(screen.queryByRole("link", { name: "View usage" })).toBeNull();
  });

  it.each([
    ["before the setting has answered", { isResolved: false }],
    ["when the setting can't be read", { isError: true }],
    ["when the setting says payments are off", {}],
  ])("on a hosted build, keeps the usage link %s", async (_when, setting) => {
    env.cloud = true;
    Object.assign(payments, { enabled: false, ...setting });
    setup("PRO");
    render(<UsageLimitReachedCard />);

    expect(
      await screen.findByRole("link", { name: "View usage" }),
    ).toBeDefined();
    expect(screen.queryByText(/whoever runs this server/)).toBeNull();
  });

  it("keeps the usage link and no server note with billing on", async () => {
    setup("PRO");
    render(<UsageLimitReachedCard />);

    expect(
      await screen.findByRole("link", { name: "View usage" }),
    ).toBeDefined();
    expect(screen.queryByText(/whoever runs this server/)).toBeNull();
  });

  it("shows the accepted trial price and its automatic Pro start date", async () => {
    setTrialUser();
    setup("TRIAL");
    server.use(
      http.get("*/api/credits/trial", () =>
        HttpResponse.json(
          trialResponse({
            allowance_used_percent: 100,
            usage_policy: "lifetime",
            ends_at: new Date(2026, 9, 12, 12),
            offer: { ...trialOffer, unit_amount: 5013 },
          }),
        ),
      ),
    );
    render(<UsageLimitReachedCard />);
    expect(
      await screen.findByRole("button", { name: "Start Pro now · $50.13" }),
    ).toBeDefined();
    expect(screen.getByText("You’ve used your trial allowance")).toBeDefined();
    expect(
      screen.getByText(
        "Pro starts on its own on Oct 12. Start it now to keep working today.",
      ),
    ).toBeDefined();
    expect(screen.getByRole("link", { name: "View usage" })).toBeDefined();
  });
  it("continues on a linked provider only after an explicit click", async () => {
    setup();
    provider.use.mockReturnValue({
      alternative: { display_name: "ChatGPT" },
      continueHere: provider.continueHere,
      isSwitching: false,
    });
    render(<UsageLimitReachedCard sessionID="chat" />);
    const action = await screen.findByRole("button", {
      name: "Continue on ChatGPT",
    });
    expect(provider.continueHere).not.toHaveBeenCalled();
    fireEvent.click(action);
    expect(provider.continueHere).toHaveBeenCalledOnce();
  });
  it("prioritizes the blocking window and preserves draft editing", async () => {
    setup("PRO", 100, 100);
    render(<UsageLimitReachedCard />);
    expect(
      await screen.findByText("You’ve hit this week’s limit"),
    ).toBeDefined();
    expect(screen.getByText(/Oct 12/)).toBeDefined();
    expect(screen.getByText("You can keep editing your draft.")).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Upgrade to Max" }),
    ).toBeDefined();
  });
  it("does not promote an unavailable self-service tier to Enterprise", async () => {
    setup("ENTERPRISE");
    render(<UsageLimitReachedCard />);
    expect(
      await screen.findByRole("link", { name: "Contact your account team" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^upgrade/i })).toBeNull();
  });
  it("hides the limit notice while allowance remains", async () => {
    setup("PRO", 10, 20);
    const { container } = render(<UsageLimitReachedCard />);
    await waitFor(() => expect(container.innerHTML).toBe(""));
  });
  it("offers the bounded refusal retry even when cached usage is below the cap", async () => {
    setup("PRO", 10, 20);
    const refresh = vi.fn().mockResolvedValue(undefined);
    const { rerender } = render(
      <UsageLimitReachedCard
        refresh={{ checking: false, failed: true, refresh }}
      />,
    );
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    expect(refresh).toHaveBeenCalledOnce();
    expect(screen.queryByRole("button", { name: /^upgrade/i })).toBeNull();
    rerender(
      <UsageLimitReachedCard
        refresh={{ checking: true, failed: false, refresh }}
      />,
    );
    expect(screen.getByText("Refreshing your plan and usage…")).toBeDefined();
    expect(
      screen
        .getByRole("button", { name: "Checking…" })
        .hasAttribute("disabled"),
    ).toBe(true);
    rerender(
      <UsageLimitReachedCard
        refresh={{ checking: false, failed: false, refresh }}
      />,
    );
    await waitFor(() =>
      expect(screen.queryByRole("status", { name: "Usage notice" })).toBeNull(),
    );
  });
  it("lets a failed usage fetch be retried without showing invented remaining usage", async () => {
    setup();
    server.use(
      http.get(
        "*/api/chat/usage",
        () => new HttpResponse(null, { status: 503 }),
      ),
    );
    render(<UsageLimitReachedCard />);
    expect(
      await screen.findByText(
        "We couldn’t check your usage.",
        {},
        { timeout: 5000 },
      ),
    ).toBeDefined();
    setup();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("You’ve hit today’s limit")).toBeDefined();
  });
  it("pays a failed first trial charge from the notice", async () => {
    setTrialUser();
    setup("NO_TIER");
    server.use(
      http.get("*/api/credits/trial", () =>
        HttpResponse.json(
          trialResponse({
            active: false,
            status: "past_due",
            ends_at: new Date(2026, 9, 12, 12),
            payment_due: {
              amount_due: 5000,
              currency: "usd",
              payment_url: "https://invoice.stripe.com/i/acct_1/test_inv_1",
            },
          }),
        ),
      ),
    );
    render(<UsageLimitReachedCard />);
    const pay = await screen.findByRole("link", { name: "Pay $50 now" });
    expect(pay.getAttribute("href")).toBe(
      "https://invoice.stripe.com/i/acct_1/test_inv_1",
    );
    expect(screen.getByText("Your payment didn’t go through")).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Start/ })).toBeNull();
  });
  it("asks a cancel-pending trial to subscribe instead of starting Pro", async () => {
    setTrialUser();
    setup("TRIAL");
    server.use(
      http.get("*/api/credits/trial", () =>
        HttpResponse.json(
          trialResponse({
            allowance_used_percent: 100,
            usage_policy: "lifetime",
            cancel_at_period_end: true,
          }),
        ),
      ),
    );
    render(<UsageLimitReachedCard />);
    expect(
      await screen.findByRole("button", { name: "Subscribe now" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Start Pro/ })).toBeNull();
  });
});

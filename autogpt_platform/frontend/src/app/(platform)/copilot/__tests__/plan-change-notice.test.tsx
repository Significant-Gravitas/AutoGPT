import { getGetV2GetCopilotUsageQueryKey } from "@/app/api/__generated__/endpoints/chat/chat";
import type { CoPilotUsagePublic } from "@/app/api/__generated__/models/coPilotUsagePublic";
import type { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { PERSONAL } from "@/tests/integrations/org-plan-status";
import { setTrialUser } from "@/tests/integrations/trial-fixtures";
import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import type { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getOrganizationUsageQueryKey } from "../components/UsageLimits/useCopilotUsage";
import { resetCopilotChatRegistry } from "../copilotChatRegistry";
import { useCopilotStreamStore } from "../copilotStreamStore";
import {
  chatLink,
  openChat,
  PERSONAL_CHAT,
  serve,
  settle,
  usage,
  workIn,
} from "./chat-organization-helpers";
import { TEST_BACKEND_BASE_URL, waitForInputReady } from "./sse-helpers";

// The usage is read every 30 seconds and the saved subscription hardly ever,
// so when a plan ends or starts, one of them is behind for a while.

vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: () => TEST_BACKEND_BASE_URL,
    },
  };
});
vi.mock("../helpers", async (importActual) => ({
  ...(await importActual<typeof import("../helpers")>()),
  getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "test-user" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({ isPaymentEnabled: true, isResolved: true }),
}));
const router = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/copilot",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

const NO_PLAN_USAGE: CoPilotUsagePublic = {
  ...usage("NO_TIER", 100),
  state: "exhausted",
  limiting_window: "weekly",
  resets_at: null,
};

/** What each endpoint answers, to change while the page is open. */
function account(tier: SubscriptionTier, usageNow: CoPilotUsagePublic) {
  const now = {
    tier,
    usage: usageNow as CoPilotUsagePublic | Promise<CoPilotUsagePublic>,
    subscription: undefined as Promise<void> | undefined,
    subscriptionReads: 0,
    usageReads: 0,
  };
  serve({
    personal: () => {
      now.usageReads += 1;
      return now.usage;
    },
  });
  server.use(
    http.get("*/api/credits/subscription", async () => {
      now.subscriptionReads += 1;
      await now.subscription;
      return HttpResponse.json({
        tier: now.tier,
        monthly_cost: 0,
        tier_costs: { PRO: 5000, MAX: 32000 },
        proration_credit_cents: 0,
      });
    }),
  );
  return now;
}

/** The next read of the usage alone, as the page makes every 30 seconds. */
async function pollUsage(client: QueryClient) {
  await act(() =>
    client.refetchQueries({
      queryKey: getOrganizationUsageQueryKey(PERSONAL.id),
    }),
  );
  await settle();
}

function findNotice() {
  return screen.findByRole("status", { name: "Usage notice" });
}

function queryNotice() {
  return screen.queryByRole("status", { name: "Usage notice" });
}

beforeEach(() => {
  resetCopilotChatRegistry();
  useCopilotStreamStore.getState().resetAll();
  sessionStorage.clear();
  router.push.mockReset();
  setTrialUser("test-user");
});

afterEach(() => {
  useAuthStore.setState({ user: null, hasLoadedUser: false });
  useOrgTeamStore.setState({
    activeOrgID: null,
    personalOrgID: null,
    orgs: [],
    isLoaded: false,
  });
});

describe.each([
  ["Home", {}],
  ["an open chat", chatLink(PERSONAL_CHAT)],
])("on %s", (_where, link) => {
  it("says a plan is needed once the plan has ended, and leads to Billing", async () => {
    const now = account("PRO", usage("PRO", 10));
    workIn(PERSONAL);
    const client = openChat(PERSONAL_CHAT, { link });
    await waitFor(() => expect(now.usageReads).toBeGreaterThan(0));
    await waitFor(() => expect(now.subscriptionReads).toBe(1));
    await settle();
    expect(queryNotice()).toBeNull();

    now.tier = "NO_TIER";
    now.usage = NO_PLAN_USAGE;
    await pollUsage(client);

    const notice = await findNotice();
    expect(
      within(notice).getByText("Sending needs an active plan"),
    ).toBeDefined();
    expect(within(notice).queryByText(/Pro ·|Upgrade to Max|limit/)).toBeNull();
    fireEvent.click(within(notice).getByRole("button", { name: "See plans" }));
    expect(router.push).toHaveBeenCalledWith("/settings/billing");
  });

  it("never says so to someone who has just bought one, on an older usage answer", async () => {
    let answer = (_: CoPilotUsagePublic) => {};
    const now = account("PRO", usage("PRO", 0));
    workIn(PERSONAL);
    const client = openChat(PERSONAL_CHAT, { link });
    await waitForInputReady();
    await waitFor(() => expect(now.subscriptionReads).toBe(1));
    await settle();

    // An answer from before the purchase lands, and the read that checks it
    // is still on its way.
    now.usage = new Promise<CoPilotUsagePublic>((resolve) => {
      answer = resolve;
    });
    const readsBefore = now.usageReads;
    try {
      act(() => {
        client.setQueriesData(
          { queryKey: getGetV2GetCopilotUsageQueryKey() },
          { status: 200, data: NO_PLAN_USAGE },
        );
      });
      await waitFor(() => expect(now.usageReads).toBeGreaterThan(readsBefore));
      await settle();
      expect(queryNotice()).toBeNull();
    } finally {
      answer(usage("PRO", 0));
    }

    // Every copy of the usage on the page has the new answer.
    await waitFor(() => {
      const copies = client.getQueriesData<{ data: CoPilotUsagePublic }>({
        queryKey: getGetV2GetCopilotUsageQueryKey(),
      });
      expect(copies.length).toBeGreaterThan(0);
      expect(copies.every(([, copy]) => copy?.data.tier === "PRO")).toBe(true);
    });
    await settle();
    expect(queryNotice()).toBeNull();
  });

  it("never says so to them either when that older answer comes before the subscription's", async () => {
    let answerSubscription = () => {};
    const subscriptionRead = new Promise<void>((resolve) => {
      answerSubscription = resolve;
    });
    let answerUsage = (_: CoPilotUsagePublic) => {};
    const now = account("PRO", NO_PLAN_USAGE);
    now.subscription = subscriptionRead;
    workIn(PERSONAL);
    openChat(PERSONAL_CHAT, { link });
    try {
      await waitFor(() => {
        expect(now.usageReads).toBe(1);
        expect(now.subscriptionReads).toBe(1);
      });
      await settle();
      expect(queryNotice()).toBeNull();

      now.usage = new Promise<CoPilotUsagePublic>((resolve) => {
        answerUsage = resolve;
      });
    } finally {
      answerSubscription();
    }
    try {
      await waitFor(() => expect(now.usageReads).toBe(2));
      await settle();
      expect(queryNotice()).toBeNull();
    } finally {
      answerUsage(usage("PRO", 0));
    }
    await waitForInputReady();
    await settle();
    expect(queryNotice()).toBeNull();
  });

  it("goes by the usage when the saved subscription is from before the purchase", async () => {
    const now = account("NO_TIER", usage("PRO", 100));
    workIn(PERSONAL);
    openChat(PERSONAL_CHAT, { link });

    const notice = await findNotice();
    await waitFor(() => expect(now.subscriptionReads).toBe(1));
    await settle();
    expect(within(notice).getByText("Pro · daily usage reached")).toBeDefined();
    expect(
      within(notice).queryByText("Sending needs an active plan"),
    ).toBeNull();
  });

  it("checks once when the two keep disagreeing, and goes by the usage", async () => {
    const now = account("PRO", NO_PLAN_USAGE);
    workIn(PERSONAL);
    const client = openChat(PERSONAL_CHAT, { link });
    await waitFor(() => {
      expect(now.subscriptionReads).toBe(1);
      expect(now.usageReads).toBe(2);
    });

    expect(
      within(await findNotice()).getByText("Sending needs an active plan"),
    ).toBeDefined();

    await pollUsage(client);
    expect(await findNotice()).toBeDefined();
    expect(now.usageReads).toBe(3);
  });
});

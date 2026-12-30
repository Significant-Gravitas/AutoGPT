import { getGetSubscriptionStatusQueryKey } from "@/app/api/__generated__/endpoints/credits/credits";
import { PaywallGate } from "@/app/(platform)/PaywallGate/PaywallGate";
import type { CoPilotUsagePublic } from "@/app/api/__generated__/models/coPilotUsagePublic";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { setTrialUser } from "@/tests/integrations/trial-fixtures";
import { act, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import { getOrganizationUsageQueryKey } from "../components/UsageLimits/useCopilotUsage";
import { resetCopilotChatRegistry } from "../copilotChatRegistry";
import { useCopilotStreamStore } from "../copilotStreamStore";
import {
  OLD_CHAT,
  openChat,
  PERSONAL_CHAT,
  serve,
  settle,
  TEAM_CHAT,
  usage,
  whenAnswered,
  workIn,
} from "./chat-organization-helpers";
import { waitForInputReady } from "./sse-helpers";

// The full-page plan picker over a chat, for someone with no personal plan
// working in their personal organization. A team's chat runs on the team's
// plan, but only the server's answer says a chat is one.

const page = vi.hoisted(() => ({ path: "/home", search: "" }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => page.path,
  useSearchParams: () => new URLSearchParams(page.search),
  useParams: () => ({}),
}));
vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: { ...actual.environment, isLocal: () => false },
  };
});
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "test-user" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => ({
  ...(await importActual<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
  useFlagStatus: () => ({ enabled: false, ready: true }),
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({ isPaymentEnabled: true, isResolved: true }),
}));
vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: React.ReactNode }) => children,
  useOnboarding: () => ({ isOnboardingComplete: true }),
}));
vi.mock("@/app/(platform)/PaywallGate/PaywallModal", () => ({
  PaywallModal: () => <div>Plan picker</div>,
}));
vi.mock(
  "@/app/(platform)/components/WorkflowsMovedNotice/WorkflowsMovedNotice",
  () => ({ WorkflowsMovedNotice: () => null }),
);

// Every time the picker came up, so a flash counts too.
let pickerShown = 0;
const watcher = new MutationObserver(() => {
  if (screen.queryByText("Plan picker")) pickerShown += 1;
});

function openOver(chat: string, organizationId: string, path = "/home") {
  const link = { sessionId: chat, organizationId, teamId: "__org_home__" };
  page.path = path;
  page.search = new URLSearchParams(link).toString();
  return openChat(chat, { link, around: PaywallGate });
}

beforeEach(() => {
  resetCopilotChatRegistry();
  useCopilotStreamStore.getState().resetAll();
  sessionStorage.clear();
  setTrialUser("test-user");
  workIn(PERSONAL);
  pickerShown = 0;
  watcher.observe(document.body, { childList: true, subtree: true });
});

afterEach(() => {
  watcher.disconnect();
  useAuthStore.setState({ user: null, hasLoadedUser: false });
  useOrgTeamStore.setState({
    activeOrgID: null,
    personalOrgID: null,
    orgs: [],
    isLoaded: false,
  });
});

describe("the plan picker, with no personal plan", () => {
  it("never shows over a team's chat, not even while the chat loads", async () => {
    let answerChat = () => {};
    const chatRead = new Promise<null>((resolve) => {
      answerChat = () => resolve(null);
    });
    serve({ tier: "NO_TIER", openChatRead: () => chatRead });
    const client = openOver(TEAM_CHAT, ACME.id);
    try {
      await whenAnswered(client, getGetSubscriptionStatusQueryKey());
    } finally {
      await act(async () => answerChat());
    }

    await waitForInputReady();
    expect(pickerShown).toBe(0);
  });

  it.each([404, 403])(
    "shows when the chat the link names can't be opened (%i)",
    async (status) => {
      serve({
        tier: "NO_TIER",
        openChatRead: async () =>
          HttpResponse.json({ detail: "Not opened" }, { status }),
      });
      openOver(TEAM_CHAT, ACME.id);

      expect(await screen.findByText("Plan picker")).toBeDefined();
    },
  );

  it("shows once the retries for a chat that won't load are spent", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => {
      vi.useRealTimers();
    });
    let reads = 0;
    serve({
      tier: "NO_TIER",
      openChatRead: async () => {
        reads += 1;
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      },
    });
    openOver(TEAM_CHAT, ACME.id);

    // Each retry waits twice as long as the one before.
    for (const [index, wait] of [1_000, 2_000, 4_000].entries()) {
      await waitFor(() => expect(reads).toBe(index + 1));
      expect(pickerShown).toBe(0);
      await act(() => vi.advanceTimersByTimeAsync(wait));
    }

    expect(await screen.findByText("Plan picker")).toBeDefined();
    expect(reads).toBe(4);
  });

  it("shows over an old chat with no organization, whose link claims a team", async () => {
    serve({ tier: "NO_TIER" });
    openOver(OLD_CHAT, ACME.id);

    expect(await screen.findByText("Plan picker")).toBeDefined();
  });

  it("shows over a personal chat whose link claims a team", async () => {
    serve({ tier: "NO_TIER" });
    openOver(PERSONAL_CHAT, ACME.id);

    expect(await screen.findByText("Plan picker")).toBeDefined();
  });

  it("shows on another page, whatever its address says", async () => {
    serve({ tier: "NO_TIER" });
    openOver(TEAM_CHAT, ACME.id, "/library");

    await waitFor(() => expect(pickerShown).toBeGreaterThan(0));
    await waitForInputReady();
    expect(screen.getByText("Plan picker")).toBeDefined();
  });
});

describe("the plan picker, when the personal plan ends while the page is open", () => {
  /** The usage read that says so, with the subscription last read `readAgo`
   *  milliseconds earlier. */
  async function endPlan(open: () => ReturnType<typeof openOver>, readAgo = 0) {
    let tier = "PRO";
    let usageNow = usage("PRO", 10);
    serve({ personal: () => usageNow });
    server.use(
      http.get("*/api/credits/subscription", () =>
        HttpResponse.json({
          tier,
          monthly_cost: 0,
          tier_costs: { PRO: 5000, MAX: 32000 },
          proration_credit_cents: 0,
        }),
      ),
    );
    const client = open();
    const subscriptionKey = getGetSubscriptionStatusQueryKey();
    await waitForInputReady();
    await whenAnswered(client, subscriptionKey);
    await userEvent.type(
      screen.getByLabelText(/chat message input/i),
      "Half a thou",
    );
    client.setQueryData(subscriptionKey, (answer: unknown) => answer, {
      updatedAt: Date.now() - readAgo,
    });

    tier = "NO_TIER";
    usageNow = {
      ...usage("NO_TIER", 100),
      state: "exhausted",
      limiting_window: "weekly",
      resets_at: null,
    } satisfies CoPilotUsagePublic;
    await act(() =>
      client.refetchQueries({
        queryKey: getOrganizationUsageQueryKey(PERSONAL.id).slice(0, 1),
      }),
    );
    await settle();
    return client;
  }

  it.each([
    ["just now", 5_000],
    ["over a minute ago", 120_000],
  ])(
    "leaves someone typing alone, the subscription read %s",
    async (_when, readAgo) => {
      const client = await endPlan(
        () => openOver(PERSONAL_CHAT, PERSONAL.id),
        readAgo,
      );

      expect(
        await screen.findByText("Sending needs an active plan"),
      ).toBeDefined();
      await settle();
      expect(pickerShown).toBe(0);
      expect(screen.getByDisplayValue("Half a thou")).toBeDefined();

      // As when they come back to the tab.
      await act(() =>
        client.refetchQueries({ queryKey: getGetSubscriptionStatusQueryKey() }),
      );
      expect(await screen.findByText("Plan picker")).toBeDefined();
      expect(screen.getByDisplayValue("Half a thou")).toBeDefined();
    },
  );

  it("never opens over a team's chat, not even once the subscription is read again", async () => {
    const client = await endPlan(() => openOver(TEAM_CHAT, ACME.id), 120_000);
    await act(() =>
      client.refetchQueries({ queryKey: getGetSubscriptionStatusQueryKey() }),
    );
    await settle();

    expect(pickerShown).toBe(0);
    expect(screen.queryByText("Sending needs an active plan")).toBeNull();
    expect(screen.getByDisplayValue("Half a thou")).toBeDefined();
  });
});

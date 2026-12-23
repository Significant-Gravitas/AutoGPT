import { getGetV2GetSessionMockHandler } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetSubscriptionStatusMockHandler200 } from "@/app/api/__generated__/endpoints/credits/credits.msw";
import { getGetTrialsGetTrialStatusMockHandler200 } from "@/app/api/__generated__/endpoints/trials/trials.msw";
import type { CoPilotUsagePublic } from "@/app/api/__generated__/models/coPilotUsagePublic";
import type { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { BackendAPIProvider } from "@/lib/autogpt-server-api/context";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ProActivationProvider } from "@/services/pro-activation/ProActivationProvider";
import { copilotStreamErrorHandler } from "@/tests/integrations/copilot-sse";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  setTrialUser,
  trialResponse,
} from "@/tests/integrations/trial-fixtures";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { parseAsString, useQueryStates } from "nuqs";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CopilotChatHost } from "../CopilotChatHost";
import { resetCopilotChatRegistry } from "../copilotChatRegistry";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import { budgetHandlers } from "./budget-helpers";
import {
  sessionDetail,
  TEST_BACKEND_BASE_URL,
  typeAndSend,
  waitForInputReady,
} from "./sse-helpers";

// Usage, plan and payment in a chat are its own organization's, whichever
// organization is open in the app.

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

const router = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/copilot",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

const PERSONAL_CHAT = "chat-personal";
const TEAM_CHAT = "chat-team";
const CHAT_ORGANIZATION: Record<string, string> = {
  [PERSONAL_CHAT]: PERSONAL.id,
  [TEAM_CHAT]: ACME.id,
};
const PAY_URL = "https://invoice.stripe.com/i/personal";
const TEAM_NOTE =
  "Your organization's plan sets this limit. Its owner, admins and billing managers can ask AutoGPT for more.";

function usage(tier: string, daily: number): CoPilotUsagePublic {
  return {
    tier: tier as SubscriptionTier,
    daily: { percent_used: daily, resets_at: new Date("2099-10-07T00:00:00Z") },
    weekly: { percent_used: 40, resets_at: new Date("2099-10-12T00:00:00Z") },
    reset_cost: 0,
  };
}

const PAYMENT_FAILED = trialResponse({
  active: false,
  status: "past_due",
  payment_due: { amount_due: 2000, currency: "usd", payment_url: PAY_URL },
});
const NO_TRIAL = trialResponse({ active: false, converted: true });

interface Refusal {
  status: number;
  detail: string;
}
type Answer = CoPilotUsagePublic | Refusal | Promise<CoPilotUsagePublic>;

/** Each organization answers for its own usage, by the one a request names;
 *  no name is the person's personal one, as on the server. */
function serve({
  personal = usage("PRO", 10),
  team = usage("PRO", 10),
  tier = "PRO",
  trial = NO_TRIAL,
}: {
  personal?: Answer | (() => Answer);
  team?: Answer | (() => Answer);
  tier?: SubscriptionTier;
  trial?: ReturnType<typeof trialResponse>;
}) {
  const asked: string[] = [];
  server.use(
    getGetV2GetSessionMockHandler(({ params }) => {
      const id = String(params.sessionId);
      return {
        ...sessionDetail(),
        id,
        organization_id: CHAT_ORGANIZATION[id],
      };
    }),
    http.get("*/api/chat/usage", async ({ request }) => {
      const organization = request.headers.get("X-Org-Id") ?? PERSONAL.id;
      asked.push(organization);
      const answer = organization === ACME.id ? team : personal;
      const body = await (typeof answer === "function" ? answer() : answer);
      return HttpResponse.json(body, {
        status: "status" in body ? body.status : 200,
      });
    }),
    getGetSubscriptionStatusMockHandler200({
      tier,
      monthly_cost: 0,
      tier_costs: { PRO: 5000, MAX: 32000 },
      proration_credit_cents: 0,
    }),
    getGetTrialsGetTrialStatusMockHandler200(trial),
    http.get("*/api/chat/sessions/:sessionId/at-reset", () =>
      HttpResponse.json({ jobs: [] }),
    ),
    http.get("*/api/review/session/*", () => HttpResponse.json([])),
    // Last, since the first handler that matches answers.
    ...budgetHandlers({ usage: usage("PRO", 0) }),
  );
  return { asked };
}

function workIn(open: typeof ACME, orgs = [PERSONAL, ACME]) {
  useOrgTeamStore.setState({
    activeOrgID: open.id,
    personalOrgID: PERSONAL.id,
    orgs,
    isLoaded: true,
  });
}

function chatLink(chat: string) {
  return {
    sessionId: chat,
    organizationId: CHAT_ORGANIZATION[chat],
    teamId: "__org_home__",
  };
}

/** The chat the link names, keyed by it as `CopilotPage` mounts it, and links
 *  to both chats, as in the sidebar. */
function Chats() {
  const [{ sessionId }, open] = useQueryStates({
    sessionId: parseAsString,
    organizationId: parseAsString,
    teamId: parseAsString,
  });
  return (
    <>
      <button onClick={() => void open(chatLink(PERSONAL_CHAT))}>
        Personal chat
      </button>
      <button onClick={() => void open(chatLink(TEAM_CHAT))}>Team chat</button>
      <CopilotChatHost
        key={sessionId}
        droppedFiles={[]}
        onDroppedFilesConsumed={() => {}}
      />
    </>
  );
}

function openChat(chat: string, link: Record<string, string> = chatLink(chat)) {
  // As in the app, an answer stays fresh in the cache between chats.
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
  render(
    <QueryClientProvider client={client}>
      <NuqsTestingAdapter searchParams={link} hasMemory>
        <BackendAPIProvider>
          <OnboardingProvider>
            <TooltipProvider>
              <ProActivationProvider>
                <Chats />
              </ProActivationProvider>
            </TooltipProvider>
          </OnboardingProvider>
        </BackendAPIProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );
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
  useCopilotUIStore.setState({ initialPrompt: null });
  sessionStorage.clear();
  router.push.mockReset();
  // Home opens, and the organization with it, as OrgTeamProvider does.
  router.replace.mockReset().mockImplementation(() => {
    useOrgTeamStore.setState({ isLoaded: true });
  });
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

describe("a personal chat while a team is open", () => {
  it("keeps the failed payment's pay button, and opens personal billing", async () => {
    serve({
      personal: usage("NO_TIER", 0),
      tier: "NO_TIER",
      trial: PAYMENT_FAILED,
    });
    workIn(ACME);
    openChat(PERSONAL_CHAT);

    const notice = await findNotice();
    expect(
      within(notice).getByText("Your payment didn’t go through"),
    ).toBeDefined();
    expect(
      within(notice)
        .getByRole("link", { name: "Pay $20 now" })
        .getAttribute("href"),
    ).toBe(PAY_URL);

    await userEvent.click(
      within(notice).getByRole("button", { name: "Review billing" }),
    );

    await waitFor(() =>
      expect(router.push).toHaveBeenCalledWith("/settings/billing"),
    );
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL.id);
  });

  it("offers the person's own upgrade in the limit dialog, on personal billing", async () => {
    let isOut = false;
    serve({ personal: () => usage("PRO", isOut ? 100 : 10) });
    server.use(
      copilotStreamErrorHandler({
        baseUrl: TEST_BACKEND_BASE_URL,
        sessionId: PERSONAL_CHAT,
        status: 429,
        body: { detail: "You've reached your daily usage limit." },
      }),
    );
    workIn(ACME);
    openChat(PERSONAL_CHAT);
    await screen.findByLabelText(/chat message input/i);
    isOut = true;
    await typeAndSend("One more thing");

    const dialog = await screen.findByRole("dialog", undefined, {
      timeout: 5000,
    });
    await userEvent.click(
      await within(dialog).findByRole("button", { name: /Upgrade to Max/ }),
    );

    await waitFor(() =>
      expect(router.push).toHaveBeenCalledWith("/settings/billing?upgrade=MAX"),
    );
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL.id);
  });
});

describe("a team chat while the personal workspace is open", () => {
  it("offers no personal plan, and says who can ask for more", async () => {
    serve({ personal: usage("PRO", 10), team: usage("PRO", 100) });
    workIn(PERSONAL);
    openChat(TEAM_CHAT);

    const notice = await findNotice();
    expect(within(notice).getByText(TEAM_NOTE)).toBeDefined();
    expect(
      within(notice).queryByRole("button", { name: /Upgrade|Start Pro/ }),
    ).toBeNull();
    expect(within(notice).queryByRole("link", { name: /Pay/ })).toBeNull();
  });

  it("isn't blocked by the person's own spent plan or failed payment", async () => {
    const { asked } = serve({
      personal: usage("NO_TIER", 100),
      team: usage("PRO", 10),
      tier: "NO_TIER",
      trial: PAYMENT_FAILED,
    });
    workIn(PERSONAL);
    openChat(TEAM_CHAT);

    await waitFor(() => expect(asked).toContain(ACME.id));
    await waitFor(() =>
      expect(
        (screen.getByLabelText(/chat message input/i) as HTMLTextAreaElement)
          .disabled,
      ).toBe(false),
    );
    expect(queryNotice()).toBeNull();
    expect(asked).not.toContain(PERSONAL.id);
  });

  it("asks the team again on Try again", async () => {
    let isDown = true;
    const { asked } = serve({
      team: () =>
        isDown ? { status: 503, detail: "down" } : usage("PRO", 100),
    });
    workIn(PERSONAL);
    openChat(TEAM_CHAT);
    await screen.findByRole("button", { name: "Try again" });
    // The composer, and the notice over it, mount once the chat has loaded.
    await waitForInputReady();
    isDown = false;
    asked.length = 0;

    await userEvent.click(screen.getByRole("button", { name: "Try again" }));

    expect(await screen.findByText(TEAM_NOTE)).toBeDefined();
    expect(new Set(asked)).toEqual(new Set([ACME.id]));
  });
});

describe("two chats of different organizations, one after the other", () => {
  it("never shows one's usage in the other, while loading or from the cache", async () => {
    let answerTeam = (_usage: CoPilotUsagePublic) => {};
    const teamUsage = new Promise<CoPilotUsagePublic>((resolve) => {
      answerTeam = resolve;
    });
    const { asked } = serve({
      personal: usage("PRO", 100),
      team: () => teamUsage,
    });
    workIn(PERSONAL);
    openChat(PERSONAL_CHAT);
    expect(
      await within(await findNotice()).findByRole("button", {
        name: "Upgrade to Max",
      }),
    ).toBeDefined();

    await userEvent.click(screen.getByRole("button", { name: "Team chat" }));

    // The personal limit is in the cache and the team's isn't in yet.
    await waitFor(() => expect(asked).toContain(ACME.id));
    expect(queryNotice()).toBeNull();
    answerTeam(usage("BUSINESS", 100));
    const teamNotice = await findNotice();
    expect(within(teamNotice).getByText(TEAM_NOTE)).toBeDefined();
    expect(
      within(teamNotice).queryByRole("button", { name: "Upgrade to Max" }),
    ).toBeNull();

    await userEvent.click(
      screen.getByRole("button", { name: "Personal chat" }),
    );

    const personalNotice = await findNotice();
    expect(within(personalNotice).queryByText(TEAM_NOTE)).toBeNull();
    expect(
      within(personalNotice).getByRole("button", { name: "Upgrade to Max" }),
    ).toBeDefined();
  });
});

describe("a chat whose link names no organization", () => {
  it("shows no one's usage until the workspace opens, then its organization's", async () => {
    const { asked } = serve({
      personal: usage("PRO", 100),
      team: usage("BUSINESS", 100),
    });
    useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
    openChat(TEAM_CHAT, { sessionId: TEAM_CHAT });
    // The person's own limit is in, which says nothing about this chat.
    await waitFor(() => expect(asked).toContain(PERSONAL.id));
    await screen.findByLabelText(/chat message input/i);
    expect(queryNotice()).toBeNull();

    act(() => workIn(ACME));

    expect(
      await within(await findNotice()).findByText(TEAM_NOTE),
    ).toBeDefined();
  });
});

describe("a chat in an organization the person has left", () => {
  it("says so, with no plan, payment or retry to try", async () => {
    serve({
      personal: usage("NO_TIER", 100),
      team: {
        status: 403,
        detail: "User is not an active member of this organization",
      },
      tier: "NO_TIER",
      trial: PAYMENT_FAILED,
    });
    workIn(PERSONAL, [PERSONAL]);
    openChat(TEAM_CHAT);

    const notice = await findNotice();
    expect(
      within(notice).getByText(
        "You aren't an active member of this organization",
      ),
    ).toBeDefined();
    expect(within(notice).queryByRole("button")).toBeNull();
    expect(within(notice).queryByRole("link")).toBeNull();
  });
});

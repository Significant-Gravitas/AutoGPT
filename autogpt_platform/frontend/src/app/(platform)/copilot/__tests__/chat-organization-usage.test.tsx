import type { CoPilotUsagePublic } from "@/app/api/__generated__/models/coPilotUsagePublic";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { copilotStreamErrorHandler } from "@/tests/integrations/copilot-sse";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { setTrialUser } from "@/tests/integrations/trial-fixtures";
import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import { resetCopilotChatRegistry } from "../copilotChatRegistry";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import {
  openChat,
  PAY_URL,
  PAYMENT_FAILED,
  PERSONAL_CHAT,
  serve,
  TEAM_CHAT,
  TEAM_NOTE,
  usage,
  workIn,
} from "./chat-organization-helpers";
import {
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
    expect(await screen.findByText("You're now in Personal")).toBeDefined();
  });

  it("doesn't go to billing, or say it switched, when the personal organization never opens", async () => {
    serve({
      personal: usage("NO_TIER", 0),
      tier: "NO_TIER",
      trial: PAYMENT_FAILED,
    });
    router.replace.mockImplementation(() => {});
    workIn(ACME);
    openChat(PERSONAL_CHAT);
    const review = await within(await findNotice()).findByRole("button", {
      name: "Review billing",
    });
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => {
      vi.useRealTimers();
    });

    fireEvent.click(review);
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    // Past how long a switch is waited for.
    await act(() => vi.advanceTimersByTimeAsync(20_000));

    expect(router.push).not.toHaveBeenCalled();
    expect(screen.queryByText("You're now in Personal")).toBeNull();
  });

  it.each([
    ["opened another organization", () => workIn(ACME)],
    [
      "went to another page",
      () => {
        window.history.pushState(null, "", "/library");
        useOrgTeamStore.setState({ isLoaded: true });
      },
    ],
  ])(
    "leaves the person where they are when they %s while billing was opening",
    async (_what, goElsewhere) => {
      const start = window.location.href;
      onTestFinished(() => window.history.replaceState(null, "", start));
      serve({
        personal: usage("NO_TIER", 0),
        tier: "NO_TIER",
        trial: PAYMENT_FAILED,
      });
      router.replace.mockImplementation(() => {});
      workIn(ACME);
      openChat(PERSONAL_CHAT);
      await userEvent.click(
        await within(await findNotice()).findByRole("button", {
          name: "Review billing",
        }),
      );
      await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));

      act(goElsewhere);
      // Long enough for the switch to have settled, either way.
      await act(() => new Promise((resolve) => setTimeout(resolve, 300)));

      expect(router.push).not.toHaveBeenCalled();
      expect(screen.queryByText("You're now in Personal")).toBeNull();
    },
  );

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
      await within(dialog).findByRole("button", { name: "Upgrade to Max" }),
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
      within(notice).queryByRole("button", { name: /^(Upgrade|Start Pro)/ }),
    ).toBeNull();
    expect(within(notice).queryByRole("link", { name: /^Pay / })).toBeNull();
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
    openChat(TEAM_CHAT, { link: { sessionId: TEAM_CHAT } });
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

describe("a chat whose link names no organization, in an open workspace", () => {
  it("shows no usage until the chat has loaded", async () => {
    let answerChat = () => {};
    const chatRead = new Promise<null>((resolve) => {
      answerChat = () => resolve(null);
    });
    const { asked } = serve({
      personal: usage("PRO", 100),
      openChatRead: () => chatRead,
    });
    workIn(PERSONAL);
    openChat(PERSONAL_CHAT, { link: { sessionId: PERSONAL_CHAT } });
    await waitFor(() => expect(asked).toContain(PERSONAL.id));
    await screen.findByLabelText(/chat message input/i);
    // Long enough for the answer to be on screen, if it were shown.
    await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
    const shownBefore = queryNotice();
    await act(async () => answerChat());

    expect(shownBefore).toBeNull();
    expect(await findNotice()).toBeDefined();
  });
});

describe("a new chat, before the workspace opens", () => {
  it("shows a team's member no personal limit or upgrade", async () => {
    const { asked } = serve({
      personal: usage("PRO", 100),
      team: usage("PRO", 100),
    });
    useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
    openChat(TEAM_CHAT, { link: {} });
    await waitFor(() => expect(asked).toContain(PERSONAL.id));
    // Long enough for the answer to be on screen, if it were shown.
    await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
    const shownBefore = queryNotice();

    act(() => workIn(ACME));

    expect(
      await within(await findNotice()).findByText(TEAM_NOTE),
    ).toBeDefined();
    expect(shownBefore).toBeNull();
  });
});

describe("a chat in an organization the person has left", () => {
  it("says so in the limit dialog too, with no Try again", async () => {
    let hasLeft = false;
    serve({
      team: () =>
        hasLeft
          ? {
              status: 403,
              detail: "User is not an active member of this organization",
            }
          : usage("PRO", 10),
    });
    server.use(
      copilotStreamErrorHandler({
        baseUrl: TEST_BACKEND_BASE_URL,
        sessionId: TEAM_CHAT,
        status: 429,
        body: { detail: "You've reached your daily usage limit." },
      }),
    );
    workIn(PERSONAL);
    openChat(TEAM_CHAT);
    await waitForInputReady();
    hasLeft = true;
    await typeAndSend("One more thing");

    const dialog = await screen.findByRole("dialog", {
      name: "You aren't an active member of this organization",
    });
    expect(
      within(dialog).queryByRole("button", { name: "Try again" }),
    ).toBeNull();
    expect(
      within(dialog).getByRole("button", { name: "Back to my work" }),
    ).toBeDefined();
  });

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

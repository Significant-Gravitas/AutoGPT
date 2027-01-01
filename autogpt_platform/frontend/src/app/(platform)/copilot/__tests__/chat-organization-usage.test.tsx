import type { CoPilotUsagePublic } from "@/app/api/__generated__/models/coPilotUsagePublic";
import { getGetV2GetSessionQueryKey } from "@/app/api/__generated__/endpoints/chat/chat";
import { getGetV2GetOrganizationPlanQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { copilotStreamErrorHandler } from "@/tests/integrations/copilot-sse";
import {
  ACME,
  PERSONAL,
  planStatus,
} from "@/tests/integrations/org-plan-status";
import { setTrialUser } from "@/tests/integrations/trial-fixtures";
import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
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
import { resetCopilotChatRegistry } from "../copilotChatRegistry";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { HomeNotices } from "../components/HomeNotices/HomeNotices";
import { getOrganizationUsageQueryKey } from "../components/UsageLimits/useCopilotUsage";
import { ShareChatDialog } from "../sharing/ShareChatDialog";
import { useCopilotUIStore } from "../store";
import { useVoiceMode } from "../voice/useVoiceMode";
import {
  openChat,
  PAY_URL,
  PAYMENT_FAILED,
  PERSONAL_CHAT,
  serve,
  settle,
  TEAM_CHAT,
  TEAM_NOTE,
  usage,
  whenAnswered,
  workIn,
} from "./chat-organization-helpers";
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
vi.mock("@/lib/auth/actions", async (importActual) => ({
  ...(await importActual<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test" }),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "test-user" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
const organizations = vi.hoisted(() => ({ on: false }));
const voice = vi.hoisted(() => ({ on: false }));
vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => ({
  ...(await importActual<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) =>
    (organizations.on && flag === "SHOW_ORG_SETTINGS") ||
    (voice.on && flag === "copilot-voice-mode"),
  useFlagStatus: (flag: string) => ({
    enabled: organizations.on && flag === "SHOW_ORG_SETTINGS",
    ready: true,
  }),
}));
vi.mock("../voice/useVoiceMode", async (importActual) => {
  const actual = await importActual<typeof import("../voice/useVoiceMode")>();
  return { ...actual, useVoiceMode: vi.fn(actual.useVoiceMode) };
});
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({ isPaymentEnabled: true, isResolved: true }),
}));

const EXPERT_ID = "3f8b0f7e-9f30-4a3b-a6a1-000000000001";

const router = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/copilot",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

/** A microphone that records, and one chunk of sound when it stops. */
function stubRecorder() {
  const track = { stop: vi.fn() };
  vi.stubGlobal(
    "MediaRecorder",
    class {
      static isTypeSupported = () => true;
      mimeType = "audio/webm";
      ondataavailable: ((event: { data: Blob }) => void) | null = null;
      onstop: (() => void) | null = null;
      start() {}
      stop() {
        this.ondataavailable?.({ data: new Blob(["sound"]) });
        this.onstop?.();
      }
    },
  );
  const devices = Object.getOwnPropertyDescriptor(navigator, "mediaDevices");
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: async () => ({ getTracks: () => [track] }) },
  });
  onTestFinished(() => {
    vi.unstubAllGlobals();
    if (devices) Object.defineProperty(navigator, "mediaDevices", devices);
    else Reflect.deleteProperty(navigator, "mediaDevices");
  });
  return { track };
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
    [
      "opened another chat",
      () => {
        window.history.pushState(null, "", "/home?sessionId=another-chat");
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
      // The switch ends on that, either way.
      await settle();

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

    try {
      await userEvent.click(screen.getByRole("button", { name: "Team chat" }));

      // The personal limit is in the cache and the team's isn't in yet.
      await waitFor(() => expect(asked).toContain(ACME.id));
      expect(queryNotice()).toBeNull();
    } finally {
      answerTeam(usage("BUSINESS", 100));
    }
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
    const client = openChat(PERSONAL_CHAT, {
      link: { sessionId: PERSONAL_CHAT },
    });
    try {
      await waitFor(() => expect(asked).toContain(PERSONAL.id));
      await screen.findByLabelText(/chat message input/i);
      await whenAnswered(client, getOrganizationUsageQueryKey(PERSONAL.id));
      expect(queryNotice()).toBeNull();
    } finally {
      await act(async () => answerChat());
    }

    expect(await findNotice()).toBeDefined();
  });
});

describe("a shared team chat while the personal workspace is open", () => {
  /** As the server does, answers for the chat in its own organization alone. */
  function shareTeamChat() {
    const asked: (string | null)[][] = [];
    let isShared = true;
    server.use(
      http.get(
        `*/api/chat/sessions/${TEAM_CHAT}/share/state`,
        ({ request }) => {
          const organization = request.headers.get("X-Org-Id");
          asked.push([organization, request.headers.get("X-Team-Id")]);
          if (organization !== ACME.id)
            return HttpResponse.json({ detail: "Not found" }, { status: 404 });
          return HttpResponse.json({
            is_shared: isShared,
            share_token: isShared
              ? "11111111-2222-3333-4444-555555555555"
              : null,
            auto_share_executions: false,
            message_count: 1,
            linked_run_count: 0,
            file_count: 0,
          });
        },
      ),
      http.delete(`*/api/chat/sessions/${TEAM_CHAT}/share`, () => {
        isShared = false;
        return new HttpResponse(null, { status: 204 });
      }),
    );
    return asked;
  }

  it("says it is shared, asked in the chat's organization and team alone", async () => {
    serve({
      openChatRead: async () =>
        HttpResponse.json({
          ...sessionDetail(),
          id: TEAM_CHAT,
          organization_id: ACME.id,
          team_id: "team-a",
        }),
    });
    const asked = shareTeamChat();
    workIn(PERSONAL);
    openChat(TEAM_CHAT);

    expect(await screen.findByText("This chat is shared")).toBeDefined();
    expect(asked).toEqual([[ACME.id, "team-a"]]);
  });

  it("still says so when a refresh of the chat fails", async () => {
    let isDown = false;
    serve({
      openChatRead: async () =>
        isDown ? HttpResponse.json({ detail: "Down" }, { status: 500 }) : null,
    });
    shareTeamChat();
    workIn(PERSONAL);
    const client = openChat(TEAM_CHAT);
    await screen.findByText("This chat is shared");

    isDown = true;
    const queryKey = getGetV2GetSessionQueryKey(TEAM_CHAT);
    await act(() => client.invalidateQueries({ queryKey }));
    await waitFor(() =>
      expect(
        client
          .getQueryCache()
          .findAll({ queryKey })
          .map((query) => query.state.status),
      ).toContain("error"),
    );
    await settle();

    expect(screen.getByText("This chat is shared")).toBeDefined();
  });

  it("stops saying so once the share dialog stops sharing", async () => {
    serve({});
    shareTeamChat();
    workIn(PERSONAL);
    openChat(TEAM_CHAT, {
      around: ({ children }) => (
        <>
          {children}
          <ShareChatDialog
            sessionId={TEAM_CHAT}
            organizationId={ACME.id}
            open
            onOpenChange={() => {}}
          />
        </>
      ),
    });
    await screen.findByText("This chat is shared");

    fireEvent.click(
      await screen.findByRole("button", { name: "Stop sharing" }),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "Confirm stop sharing" }),
    );

    await waitFor(() =>
      expect(screen.queryByText("This chat is shared")).toBeNull(),
    );
  });
});

describe("a new chat, before the workspace opens", () => {
  it("shows a team's member no personal limit or upgrade", async () => {
    const { asked } = serve({
      personal: usage("PRO", 100),
      team: usage("PRO", 100),
    });
    useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
    const client = openChat(TEAM_CHAT, { link: {} });
    await waitFor(() => expect(asked).toContain(PERSONAL.id));
    await whenAnswered(client, getOrganizationUsageQueryKey(null));
    const shownBefore = queryNotice();

    act(() => workIn(ACME));

    expect(
      await within(await findNotice()).findByText(TEAM_NOTE),
    ).toBeDefined();
    expect(shownBefore).toBeNull();
  });
});

describe("a new chat in an organization with no plan", () => {
  it("keeps the draft editable, as its notice says, and sends nothing", async () => {
    const created = vi.fn();
    serve({ team: { ...usage("NO_TIER", 100), state: "exhausted" } });
    server.use(
      http.post("*/api/chat/sessions", () => {
        created();
        return HttpResponse.json({}, { status: 402 });
      }),
    );
    workIn(ACME);
    openChat(TEAM_CHAT, { link: {} });

    const notice = await findNotice();
    expect(
      within(notice).getByText("Your organization needs an active plan"),
    ).toBeDefined();
    expect(
      within(notice).getByText("You can keep editing your draft."),
    ).toBeDefined();
    await waitForInputReady();
    const input = screen.getByLabelText(
      /chat message input/i,
    ) as HTMLTextAreaElement;
    await userEvent.type(input, "Plan the offsite{Enter}");

    expect(input.value).toBe("Plan the offsite");
    expect(screen.getByRole("button", { name: "Submit" })).toHaveProperty(
      "disabled",
      true,
    );
    expect(created).not.toHaveBeenCalled();
  });
});

describe("a new chat of somebody who can ask for the organization's plan", () => {
  function answerPlan(state: string) {
    server.use(
      http.get(`*/api/orgs/${ACME.id}/plan-status`, () =>
        HttpResponse.json(
          planStatus({ state: "none", can_renew: true, ends_at: null }),
        ),
      ),
      http.get(`*/api/orgs/${ACME.id}/plan`, () =>
        HttpResponse.json({ org_id: ACME.id, state, can_renew: true }),
      ),
    );
  }

  it("says that there is no plan yet, in place of the usage notice", async () => {
    serve({ team: { ...usage("NO_TIER", 100), state: "exhausted" } });
    answerPlan("none");
    workIn(ACME);
    openChat(TEAM_CHAT, { link: {} });

    expect(
      await screen.findByRole("region", { name: "Acme has no plan yet" }),
    ).toBeDefined();
    expect(queryNotice()).toBeNull();
  });

  it("asks for the usage again when the plan is there and the usage says otherwise", async () => {
    let reads = 0;
    const { asked } = serve({
      team: () => {
        reads += 1;
        return reads > 1
          ? usage("BUSINESS", 0)
          : { ...usage("NO_TIER", 100), state: "exhausted" };
      },
    });
    answerPlan("active");
    workIn(ACME);
    openChat(TEAM_CHAT, { link: {} });

    await waitFor(() => expect(asked).toEqual([ACME.id, ACME.id]));
    await typeAndSend("Plan the offsite");
    await waitFor(() =>
      expect(
        (screen.getByLabelText(/chat message input/i) as HTMLTextAreaElement)
          .value,
      ).toBe(""),
    );
  });

  it("goes back to the usage notice when the usage stays without a plan", async () => {
    const { asked } = serve({
      team: { ...usage("NO_TIER", 100), state: "exhausted" },
    });
    answerPlan("active");
    workIn(ACME);
    openChat(TEAM_CHAT, { link: {} });

    await waitFor(() => expect(asked).toEqual([ACME.id, ACME.id]));
    await waitFor(() => expect(queryNotice()).not.toBeNull());
  });
});

describe("an open chat whose organization's plan ends", () => {
  it("keeps what was typed, and takes it again once the plan is back", async () => {
    let state = "active";
    serve({
      team: () => usage(state === "ended" ? "NO_TIER" : "PRO", 10),
      openChatRead: async () =>
        HttpResponse.json({
          ...sessionDetail({
            messages: [
              { role: "user", content: "Who should I call?", sequence: 0 },
              { role: "assistant", content: "Call Northwind.", sequence: 1 },
            ],
          }),
          id: TEAM_CHAT,
          organization_id: ACME.id,
        }),
    });
    server.use(
      http.get(`*/api/orgs/${ACME.id}/plan`, () =>
        HttpResponse.json({ org_id: ACME.id, state, can_renew: false }),
      ),
      http.get(`*/api/orgs/${ACME.id}/members`, () =>
        HttpResponse.json([
          {
            id: "m-1",
            user_id: "owner",
            email: "owner@acme.test",
            name: null,
            is_owner: true,
            is_you: false,
          },
        ]),
      ),
    );
    workIn(ACME);
    const client = openChat(TEAM_CHAT);
    await waitForInputReady();
    const input = () =>
      screen.getByLabelText(/chat message input/i) as HTMLTextAreaElement;
    await userEvent.type(input(), "And who after that?");

    state = "ended";
    await act(() => client.invalidateQueries());

    expect(
      await screen.findByText(
        "Acme's plan ended. This chat is open to read, and everything is saved.",
      ),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Ask the owner to renew" }),
    ).toBeDefined();
    expect(input().disabled).toBe(true);
    expect(input().value).toBe("And who after that?");
    expect(screen.getByText("Call Northwind.")).toBeDefined();
    expect(queryNotice()).toBeNull();

    state = "active";
    await act(() => client.invalidateQueries());

    await waitFor(() => expect(input().disabled).toBe(false));
    expect(input().value).toBe("And who after that?");
    expect(screen.queryByText(/^Acme's plan ended/)).toBeNull();
  });

  it.each([
    ["none", "platform", true],
    ["canceled", "platform", true],
    ["none", "codex", false],
    ["canceled", "codex", false],
    ["ended", "codex", true],
  ] as const)(
    "with a plan that is %s, a chat that runs on %s is off: %s",
    async (state, llm_auth_provider, isOff) => {
      serve({
        team: { ...usage("NO_TIER", 100), state: "exhausted" },
        openChatRead: async () =>
          HttpResponse.json({
            ...sessionDetail({
              metadata: {
                dry_run: false,
                builder_graph_id: null,
                llm_auth_provider,
              },
            }),
            id: TEAM_CHAT,
            organization_id: ACME.id,
          }),
      });
      server.use(
        http.get(`*/api/orgs/${ACME.id}/plan`, () =>
          HttpResponse.json({ org_id: ACME.id, state, can_renew: true }),
        ),
      );
      workIn(ACME);
      const client = openChat(TEAM_CHAT);

      await whenAnswered(client, getOrganizationUsageQueryKey(ACME.id));
      await whenAnswered(client, getGetV2GetOrganizationPlanQueryKey(ACME.id));
      await waitFor(() =>
        expect(
          screen.getByLabelText<HTMLTextAreaElement>(/chat message input/i)
            .disabled,
        ).toBe(isOff),
      );
      await waitFor(() =>
        expect(screen.queryByText(/^Acme('s plan| has no plan)/) !== null).toBe(
          isOff,
        ),
      );
      expect(queryNotice()).toBeNull();
    },
  );

  it("keeps Stop on a recording that runs when the plan ends, and its text in the box", async () => {
    const recording = stubRecorder();
    let state = "active";
    serve({ team: () => usage(state === "ended" ? "NO_TIER" : "PRO", 10) });
    server.use(
      http.get(`*/api/orgs/${ACME.id}/plan`, () =>
        HttpResponse.json({ org_id: ACME.id, state, can_renew: true }),
      ),
      http.post("*/api/transcribe", () =>
        HttpResponse.json({ text: "Call Northwind too" }),
      ),
    );
    workIn(ACME);
    const client = openChat(TEAM_CHAT);
    await waitForInputReady();
    const input =
      screen.getByLabelText<HTMLTextAreaElement>(/chat message input/i);
    await userEvent.type(input, "First Oak Street.");
    await userEvent.click(
      screen.getByRole("button", { name: "Start recording" }),
    );
    const stop = await screen.findByRole<HTMLButtonElement>("button", {
      name: "Stop recording",
    });

    state = "ended";
    await act(() => client.invalidateQueries());
    await screen.findByText(/^Acme's plan ended/);

    expect(stop.disabled).toBe(false);
    await userEvent.click(stop);
    expect(recording.track.stop).toHaveBeenCalled();
    await waitFor(() =>
      expect(input.value).toBe("First Oak Street. Call Northwind too"),
    );
    expect(input.disabled).toBe(true);
    expect(
      screen.getByRole<HTMLButtonElement>("button", {
        name: "Start recording",
      }).disabled,
    ).toBe(true);
  });
});

describe("a reply read aloud by the server", () => {
  it.each([
    [
      "Acme's chat while the personal organization is open",
      TEAM_CHAT,
      PERSONAL,
      ACME,
    ],
    ["a personal chat while Acme is open", PERSONAL_CHAT, ACME, PERSONAL],
  ])(
    "counts in the chat's own organization: %s",
    async (_what, chat, open, own) => {
      voice.on = true;
      onTestFinished(() => {
        voice.on = false;
      });
      serve({
        openChatRead: async () =>
          HttpResponse.json({
            ...sessionDetail({
              messages: [
                { role: "user", content: "Who should I call?", sequence: 0 },
                { role: "assistant", content: "Call Northwind.", sequence: 1 },
              ],
            }),
            id: chat,
            organization_id: own.id,
          }),
      });
      const asked: (string | null)[] = [];
      server.use(
        http.post("*/api/chat/speech", ({ request }) => {
          asked.push(request.headers.get("X-Org-Id"));
          return HttpResponse.json({ detail: "off" }, { status: 503 });
        }),
      );
      workIn(open);
      openChat(chat);

      await userEvent.click(
        await screen.findByRole("button", { name: "Read aloud" }),
      );

      await waitFor(() => expect(asked).toEqual([own.id]));
      // Voice mode speaks for the same one.
      expect(vi.mocked(useVoiceMode).mock.lastCall?.[0]).toMatchObject({
        sessionId: chat,
        organizationId: own.id,
      });
    },
  );
});

describe("a chat on the person's own connection, without a plan", () => {
  it.each([
    ["none", "when"],
    ["canceled", "again when"],
  ])("takes messages, but no upload and no voice: %s", async (state, when) => {
    voice.on = true;
    onTestFinished(() => {
      voice.on = false;
    });
    serve({
      team: { ...usage("NO_TIER", 100), state: "exhausted" },
      openChatRead: async () =>
        HttpResponse.json({
          ...sessionDetail({
            metadata: {
              dry_run: false,
              builder_graph_id: null,
              llm_auth_provider: "codex",
            },
          }),
          id: TEAM_CHAT,
          organization_id: ACME.id,
        }),
    });
    server.use(
      http.get(`*/api/orgs/${ACME.id}/plan`, () =>
        HttpResponse.json({ org_id: ACME.id, state, can_renew: true }),
      ),
    );
    workIn(ACME);
    const client = openChat(TEAM_CHAT);
    await waitForInputReady();
    await whenAnswered(client, getGetV2GetOrganizationPlanQueryKey(ACME.id));
    const input =
      screen.getByLabelText<HTMLTextAreaElement>(/chat message input/i);
    expect(input.disabled).toBe(false);

    const reason = `Files can be added ${when} Acme has a plan`;
    fireEvent.paste(input, {
      clipboardData: {
        files: [new File(["x"], "x.png", { type: "image/png" })],
        items: [],
        getData: () => "",
      },
    });
    expect(await screen.findByText(reason)).toBeDefined();
    expect(screen.queryByText("x.png")).toBeNull();

    await userEvent.type(input, "@");
    const connect = await screen.findByRole("option", {
      name: /^Connect an integration/,
    });
    expect(connect.textContent).toContain(
      `Services can be connected ${when} Acme has a plan`,
    );
    fireEvent.mouseDown(connect);
    await settle();
    expect(screen.queryByRole("dialog")).toBeNull();
    // Enter takes nothing and sends nothing; Tab moves on, and closes the list.
    await userEvent.hover(connect);
    await waitFor(() =>
      expect(
        screen
          .getByRole("option", { name: /^Connect an integration/ })
          .getAttribute("aria-selected"),
      ).toBe("true"),
    );
    await userEvent.keyboard("{Enter}");
    await settle();
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(input.value).toBe("@");
    await userEvent.tab();
    expect(document.activeElement).not.toBe(input);
    expect(
      screen.queryByRole("option", { name: /^Connect an integration/ }),
    ).toBeNull();
    await userEvent.clear(input);

    fireEvent.pointerDown(screen.getByTestId("composer-plus-button"), {
      button: 0,
    });
    for (const [name, said] of [
      ["Attach file", reason],
      [
        "Voice mode",
        when === "when"
          ? "Starts when Acme has a plan"
          : "Starts again when Acme has a plan",
      ],
      ["Connect service", `Services can be connected ${when} Acme has a plan`],
    ] as const) {
      const item = await screen.findByRole("menuitem", {
        name: new RegExp(`^${name}`),
      });
      expect(item.getAttribute("aria-disabled")).toBe("true");
      expect(within(item).getByText(said)).toBeDefined();
    }
    expect(
      screen
        .getByRole("menuitem", { name: "Skills" })
        .getAttribute("aria-disabled"),
    ).toBeNull();
  });
});

describe("the banner over an open chat whose plan has ended", () => {
  const BANNER = /Workflows and chats are read-only until it's renewed/;
  const LINE = /^Acme's plan ended.*This chat is open to read/;
  const ENDED = { org_id: ACME.id, state: "ended", can_renew: false };

  function openEnded(readPlan = () => HttpResponse.json(ENDED)) {
    organizations.on = true;
    onTestFinished(() => {
      organizations.on = false;
    });
    server.use(
      http.get(`*/api/orgs/${ACME.id}/plan-status`, () =>
        HttpResponse.json(planStatus({ state: "ended", can_renew: false })),
      ),
      http.get(`*/api/orgs/${ACME.id}/plan`, readPlan),
    );
    workIn(ACME);
    return openChat(TEAM_CHAT);
  }
  it("stays until the line with its button stands on the message box", async () => {
    serve({ team: usage("NO_TIER", 100) });
    let answer = () => {};
    const members = new Promise<void>((resolve) => {
      answer = resolve;
    });
    onTestFinished(() => answer());
    server.use(
      http.get(`*/api/orgs/${ACME.id}/members`, async () => {
        await members;
        return HttpResponse.json([]);
      }),
    );
    const client = openEnded();

    await whenAnswered(client, getGetV2GetOrganizationPlanQueryKey(ACME.id));
    expect(await screen.findByText(BANNER)).toBeDefined();
    expect(screen.queryByText(LINE)).toBeNull();

    answer();
    expect(await screen.findByText(LINE)).toBeDefined();
    await waitFor(() => expect(screen.queryByText(BANNER)).toBeNull());
  });

  it("stays when the plan can't be read, and the box with it", async () => {
    serve({ team: usage("PRO", 10) });
    openEnded(() => HttpResponse.json({ detail: "down" }, { status: 503 }));

    expect(await screen.findByText(BANNER)).toBeDefined();
    await waitForInputReady();
    expect(screen.getByText(BANNER)).toBeDefined();
  });

  it("stays over the chat of an expert who was let go, which has no box", async () => {
    serve({
      team: usage("NO_TIER", 100),
      openChatRead: async () =>
        HttpResponse.json({
          ...sessionDetail({ expert_id: EXPERT_ID }),
          id: TEAM_CHAT,
          organization_id: ACME.id,
        }),
    });
    server.use(
      getListExpertIdentitiesMockHandler([
        {
          id: EXPERT_ID,
          name: "Maria",
          role: "Operations",
          avatar_url: null,
          is_archived: true,
        },
      ]),
    );
    const client = openEnded();

    await whenAnswered(client, getGetV2GetOrganizationPlanQueryKey(ACME.id));
    expect(await screen.findByText(BANNER)).toBeDefined();
    await waitFor(() =>
      expect(screen.queryByLabelText(/chat message input/i)).toBeNull(),
    );
    expect(screen.getByText(BANNER)).toBeDefined();
  });
});

describe("Home's bar, in an organization without a plan", () => {
  const BAR = /^You're invited to join Globex/;
  const DAY = 24 * 60 * 60_000;

  function openHome(team: ReturnType<typeof usage>) {
    organizations.on = true;
    onTestFinished(() => {
      organizations.on = false;
    });
    serve({ team });
    server.use(
      http.get(`*/api/orgs/${ACME.id}/plan-status`, () =>
        HttpResponse.json(planStatus({ state: "none", ends_at: null })),
      ),
      http.get(`*/api/orgs/${ACME.id}/plan`, () =>
        HttpResponse.json({ org_id: ACME.id, state: "none", can_renew: false }),
      ),
      http.get("*/api/invitations/pending", () =>
        HttpResponse.json([
          {
            id: "inv-1",
            org_id: "org-globex",
            org_name: "Globex",
            org_slug: "globex",
            is_admin: false,
            is_billing_manager: false,
            invited_by: "Dana",
            expires_at: new Date(Date.now() + 7 * DAY).toISOString(),
            created_at: new Date().toISOString(),
          },
        ]),
      ),
      http.get("*/api/orgs/default", () =>
        HttpResponse.json({ id: PERSONAL.id, team_plan_ready: false }),
      ),
    );
    workIn(ACME);
    return openChat(TEAM_CHAT, {
      link: {},
      around: ({ children }) => (
        <>
          <HomeNotices />
          {children}
        </>
      ),
    });
  }

  it("shows when the person's chats need no plan", async () => {
    openHome(usage("PRO", 10));

    expect(await screen.findByText(BAR)).toBeDefined();
    expect(screen.queryByText("Acme has no plan yet")).toBeNull();
  });

  it("gives way to the card when they do", async () => {
    const client = openHome({ ...usage("NO_TIER", 100), state: "exhausted" });

    expect(await screen.findByText("Acme has no plan yet")).toBeDefined();
    await waitFor(() => expect(client.isFetching()).toBe(0));
    expect(screen.queryByText(BAR)).toBeNull();
  });
});

describe("a new chat, by what the greeting picks", () => {
  it("keeps the organization's usage when a team of it is picked", async () => {
    organizations.on = true;
    onTestFinished(() => {
      organizations.on = false;
      localStorage.clear();
    });
    const { asked } = serve({
      personal: usage("PRO", 10),
      team: usage("PRO", 100),
    });
    workIn(ACME);
    useOrgTeamStore.getState().setTeams(
      ["General", "Design"].map((name) => ({
        id: name,
        name,
        slug: name,
        isDefault: name === "General",
        joinPolicy: "OPEN",
        orgId: ACME.id,
      })),
    );
    openChat(TEAM_CHAT, { link: {} });
    await findNotice();

    await userEvent.click(
      await screen.findByRole("button", { name: /^Starting in General\. / }),
    );
    await userEvent.click(
      await screen.findByRole("radio", { name: /^Design/ }),
    );

    expect(
      await screen.findByRole("button", { name: /^Starting in Design\. / }),
    ).toBeDefined();
    expect(within(await findNotice()).getByText(TEAM_NOTE)).toBeDefined();
    expect(new Set(asked)).toEqual(new Set([ACME.id]));
  });

  it("shows the usage of the organization its expert works in, once that is known", async () => {
    let answerExpert = () => {};
    const expertRead = new Promise<void>((resolve) => {
      answerExpert = resolve;
    });
    serve({ personal: usage("PRO", 100), team: usage("PRO", 100) });
    server.use(
      getListExpertIdentitiesMockHandler([
        {
          id: EXPERT_ID,
          name: "Maria",
          role: "Operations",
          avatar_url: null,
          is_archived: false,
        },
      ]),
      http.get(`*/api/experts/${EXPERT_ID}`, async () => {
        await expertRead;
        return HttpResponse.json({
          id: EXPERT_ID,
          name: "Maria",
          organization_id: PERSONAL.id,
          team_id: null,
        });
      }),
    );
    workIn(ACME);
    const client = openChat(TEAM_CHAT, {
      link: { expertId: EXPERT_ID, new: "1" },
    });
    try {
      await screen.findByLabelText(/chat message input/i);
      await whenAnswered(client, getOrganizationUsageQueryKey(ACME.id));
      expect(queryNotice()).toBeNull();
    } finally {
      await act(async () => answerExpert());
    }

    const notice = await findNotice();
    expect(
      within(notice).getByRole("button", { name: "Upgrade to Max" }),
    ).toBeDefined();
    expect(within(notice).queryByText(TEAM_NOTE)).toBeNull();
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

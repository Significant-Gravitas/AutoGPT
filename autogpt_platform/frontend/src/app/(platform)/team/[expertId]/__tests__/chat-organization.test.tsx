import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import {
  ASKED,
  serveChatAwaitingApproval,
} from "@/app/(platform)/copilot/__tests__/continued-turn-helpers";
import { folder } from "@/app/(platform)/copilot/components/ApprovalQueue/__tests__/fixtures";
import { useHeldAnswersStore } from "@/app/(platform)/copilot/components/ApprovalQueue/heldAnswersStore";
import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import { getPostV2CreateSessionResponseMock200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetExpertActivityMockHandler,
  getGetExpertMockHandler,
  getGetExpertResponseMock200,
  getListExpertRunsMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetHomeDashboardMockHandler,
  getGetHomeDashboardResponseMock200,
} from "@/app/api/__generated__/endpoints/home/home.msw";
import { getListMyExpertMemoryFactsMockHandler200 } from "@/app/api/__generated__/endpoints/memory/memory.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { COPILOT_GATE_NODE_PREFIX } from "@/components/organisms/PendingReviewsList/helpers";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  assistantTextChunks,
  createStreamHold,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  afterEach,
  beforeEach,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";
import ExpertDetailPage from "../page";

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

vi.mock("@/app/(platform)/copilot/helpers", async (importActual) => {
  const actual =
    await importActual<typeof import("@/app/(platform)/copilot/helpers")>();
  return {
    ...actual,
    getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
  };
});

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => "/team/expert-maria",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({ expertId: "expert-maria" }),
  notFound: vi.fn(),
}));

const CHAT = "chat-with-maria";
const MARIA = getGetExpertResponseMock200({
  id: "expert-maria",
  name: "Maria",
  organization_id: ACME.id,
  team_id: null,
  is_archived: false,
  avatar_url: null,
  workflows: [],
  skills: [],
});

/** The chat's server: it knows the chat only in a request that names the
 *  chat's own organization, Acme unless the test says otherwise. */
function serveAcmeChat(cards: PendingHumanReviewModel[], org = ACME) {
  const waiting = new Map(
    cards.map((card) => [
      card.node_exec_id,
      {
        ...card,
        session_id: CHAT,
        organization_id: org.id,
        team_id: null,
      },
    ]),
  );
  const seen = {
    whenSettled: () => chat.whenSettled(),
    expectReplyFollows: (panel: HTMLElement) => chat.expectReplyFollows(panel),
    /** Requests about the chat that named another organization, or none. */
    lost: [] as string[],
    answers: [] as { id: string; approved: boolean }[],
    continues: 0,
  };

  function inAcme(request: Request, answer: () => Response) {
    if (
      request.headers.get("X-Org-Id") === org.id &&
      !request.headers.get("X-Team-Id")
    )
      return answer();
    seen.lost.push(`${request.method} ${new URL(request.url).pathname}`);
    return HttpResponse.json(
      { detail: `Chat session ${CHAT} not found` },
      { status: 404 },
    );
  }

  const chat = serveChatAwaitingApproval({
    id: CHAT,
    organizationId: org.id,
    isNew: true,
    answer: inAcme,
  });
  server.use(
    http.get("*/api/chat/sessions", () =>
      HttpResponse.json({ sessions: [], total: 0 }),
    ),
    http.post("*/api/chat/sessions", () =>
      HttpResponse.json(
        getPostV2CreateSessionResponseMock200({
          id: CHAT,
          organization_id: org.id,
          team_id: null,
        }),
      ),
    ),
    http.get(`*/api/review/session/${CHAT}`, ({ request }) =>
      inAcme(request, () => HttpResponse.json([...waiting.values()])),
    ),
    http.get(`*/api/review/session/${CHAT}/answered`, ({ request }) =>
      inAcme(request, () => HttpResponse.json([])),
    ),
    http.post(`*/api/review/session/${CHAT}/continue`, ({ request }) =>
      inAcme(request, () => {
        seen.continues += 1;
        chat.startTurn();
        return new HttpResponse(null, { status: 204 });
      }),
    ),
    http.post("*/api/review/action", async ({ request }) => {
      const { reviews } = (await request.clone().json()) as {
        reviews: { node_exec_id: string; approved: boolean }[];
      };
      return inAcme(request, () => {
        for (const { node_exec_id: id, approved } of reviews) {
          waiting.delete(id);
          seen.answers.push({ id, approved });
        }
        // Only a held call's answer starts a turn; a block's review waits for
        // the chat's follow-up.
        const isHeldCall = reviews.some((r) =>
          r.node_exec_id.startsWith(COPILOT_GATE_NODE_PREFIX),
        );
        if (waiting.size === 0 && isHeldCall) chat.startTurn();
        return HttpResponse.json({
          approved_count: reviews.filter((r) => r.approved).length,
          rejected_count: reviews.filter((r) => !r.approved).length,
          failed_count: 0,
          awaiting_other_cards: waiting.size > 0,
        });
      });
    }),
  );
  return seen;
}

function workIn(open: typeof ACME) {
  useOrgTeamStore.setState({
    activeOrgID: open.id,
    activeTeamID: null,
    personalOrgID: PERSONAL.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
}

async function askMaria() {
  const user = userEvent.setup();
  render(<ExpertDetailPage />);
  await user.click(await screen.findByRole("button", { name: "Chat" }));
  const panel = await screen.findByRole("complementary", {
    name: "Chat with Maria",
  });
  await user.type(
    within(panel).getByPlaceholderText("Message Maria…"),
    "File the Q3 reports{enter}",
  );
  await within(panel).findByText(ASKED);
  return { user, panel };
}

beforeEach(() => {
  server.use(
    getGetHomeDashboardMockHandler(
      getGetHomeDashboardResponseMock200({ attention: [] }),
    ),
    getGetExpertMockHandler(MARIA),
    getListMyExpertMemoryFactsMockHandler200({
      expert_id: MARIA.id,
      items: [],
    }),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getListExpertRunsMockHandler([]),
    getGetExpertActivityMockHandler({ timezone: "UTC", days: [] }),
  );
});

const orgTeamState = useOrgTeamStore.getState();
afterEach(() => {
  vi.useRealTimers();
  resetCopilotChatRegistry();
  useHeldAnswersStore.setState({ answers: {} });
  useOrgTeamStore.setState(orgTeamState, true);
});

test.each([
  ["Approve", "the chat's organization open", true, ACME],
  ["Reject", "the chat's organization open", false, ACME],
  ["Approve", "another organization open", true, PERSONAL],
])(
  "%s answers a card waiting in the expert's chat, with %s",
  async (button, _open, approved, open) => {
    const card = folder("a", "Q3 reports");
    workIn(open);
    const seen = serveAcmeChat([card]);

    const { user, panel } = await askMaria();
    await within(panel).findByRole("heading", {
      name: "Create library folder Q3 reports",
    });
    await seen.whenSettled();
    await user.click(within(panel).getByRole("button", { name: button }));

    await waitFor(() =>
      expect(seen.answers).toEqual([{ id: card.node_exec_id, approved }]),
    );
    await seen.expectReplyFollows(panel);
    expect(seen.lost).toEqual([]);
  },
);

const GMAIL_REVIEW = {
  ...folder("a", "Q3 reports"),
  node_exec_id: "copilot-node-gmail:ab12",
  node_id: "copilot-node-gmail",
  instructions: "Gmail Send",
  payload: { to: "ada@example.com" },
};

/** Approves a review while another reply streams, so its follow-up has to be
 *  queued behind that reply, which `refuse` answers. */
async function approveWhileReplying(refuse: () => Response, org = ACME) {
  const seen = serveAcmeChat([GMAIL_REVIEW], org);
  const notices = watchErrorNotices();
  render(<Toaster />);
  const { user, panel } = await askMaria();
  await within(panel).findAllByText("Gmail Send");
  await seen.whenSettled();

  const { hold, release } = createStreamHold(4);
  onTestFinished(release);
  const queued = { refusals: 0 };
  server.use(
    http.post(`*/api/chat/sessions/${CHAT}/stream`, ({ request }) =>
      streamSseResponse(
        assistantTextChunks("Checking", { messageId: "turn-2" }),
        { abortSignal: request.signal, hold },
      ),
    ),
    http.post(`*/api/chat/sessions/${CHAT}/messages/pending`, () => {
      queued.refusals += 1;
      return refuse();
    }),
  );
  await user.type(
    within(panel).getByPlaceholderText(/Message Maria|Queue/),
    "Any news?{enter}",
  );
  await within(panel).findByRole("button", { name: "Stop" });
  await user.click(
    within(panel).getAllByRole("button", { name: /^Approve/ })[0],
  );
  /** The person carries on: the reply ends and their next message reaches
   *  the server. Every notice of the refusal has been shown long before. */
  async function carryOn() {
    release();
    await waitFor(() =>
      expect(within(panel).queryByRole("button", { name: "Stop" })).toBeNull(),
    );
    const sent: string[] = [];
    server.use(
      http.post(`*/api/chat/sessions/${CHAT}/stream`, async ({ request }) => {
        sent.push(await request.clone().text());
        return streamSseResponse(assistantTextChunks("You're welcome."), {
          abortSignal: request.signal,
        });
      }),
    );
    await user.type(
      within(panel).getByPlaceholderText("Message Maria…"),
      "Thanks, carry on with the rest{enter}",
    );
    await waitFor(() =>
      expect(sent.join()).toContain("carry on with the rest"),
    );
  }
  return { queued, notices, carryOn };
}

/** Every error notice shown from now on, by title, the ones that have since
 *  left the screen included. */
function watchErrorNotices() {
  const shown = new Set<Element>();
  const observer = new MutationObserver(() =>
    document
      .querySelectorAll("[data-sonner-toast][data-type='error']")
      .forEach((notice) => shown.add(notice)),
  );
  observer.observe(document.body, { childList: true, subtree: true });
  onTestFinished(() => observer.disconnect());
  return () =>
    Array.from(
      shown,
      (notice) => notice.querySelector("[data-title]")?.textContent,
    );
}

test("a review's follow-up that can't be queued behind a reply is reported once", async () => {
  workIn(ACME);
  const { queued, notices, carryOn } = await approveWhileReplying(
    () => new HttpResponse(null, { status: 503 }),
  );

  expect(await screen.findByText("Could not start the chat")).toBeDefined();
  await carryOn();
  expect(queued.refusals).toBe(1);
  expect(notices()).toEqual(["Could not start the chat"]);
});

test.each([
  {
    chat: "an organization's chat",
    org: ACME,
    open: PERSONAL,
    says: /^Acme has no plan[.] Saved review decisions still apply/,
    offersPlans: false,
  },
  {
    chat: "a personal chat",
    org: PERSONAL,
    open: ACME,
    says: /^Choose one to keep chatting — saved review decisions still apply/,
    offersPlans: true,
  },
])(
  "a review's follow-up refused for want of a plan in $chat shows that chat's plan notice once",
  async ({ org, open, says, offersPlans }) => {
    workIn(open);
    server.use(getGetExpertMockHandler({ ...MARIA, organization_id: org.id }));
    const { queued, notices, carryOn } = await approveWhileReplying(
      () => HttpResponse.json({ detail: "Acme has no plan." }, { status: 402 }),
      org,
    );

    expect(await screen.findByText(says)).toBeDefined();
    await carryOn();
    expect(queued.refusals).toBe(1);
    expect(notices()).toEqual(["Sending needs an active plan"]);
    expect(screen.queryAllByText("See plans")).toHaveLength(
      offersPlans ? 1 : 0,
    );
  },
);

test("Open in Chat opens the chat in its own organization", async () => {
  workIn(PERSONAL);
  serveAcmeChat([]);

  const { panel } = await askMaria();

  const link = within(panel).getByRole("link", { name: "Open in Chat" });
  expect(link.getAttribute("href")).toBe(
    `/copilot?sessionId=${CHAT}&organizationId=${ACME.id}&teamId=__org_home__`,
  );
});

test("the expert's chat continues with one of two cards answered", async () => {
  workIn(ACME);
  const seen = serveAcmeChat([folder("a", "Alpha"), folder("b", "Beta")]);

  const { user, panel } = await askMaria();
  await within(panel).findByRole("heading", {
    name: "Create library folder Alpha",
  });
  await seen.whenSettled();
  await user.click(
    within(panel).getAllByRole("button", { name: "Approve" })[0],
  );
  await user.click(
    await within(panel).findByRole("button", { name: "Close and continue" }),
  );

  await waitFor(() => expect(seen.continues).toBe(1));
  await seen.expectReplyFollows(panel);
  expect(seen.lost).toEqual([]);
});

test("an answer that lands after a new task started leaves the new chat alone", async () => {
  const card = folder("a", "Q3 reports");
  workIn(ACME);
  const seen = serveAcmeChat([card]);
  const { user, panel } = await askMaria();
  await within(panel).findByRole("heading", {
    name: "Create library folder Q3 reports",
  });
  await seen.whenSettled();

  let landAnswer = () => {};
  const answerLands = new Promise<void>((resolve) => {
    landAnswer = resolve;
  });
  let cardReads = 0;
  let newChatReads = 0;
  const newChat = serveChatAwaitingApproval({
    id: "new-chat",
    organizationId: ACME.id,
    isNew: true,
    answer: (_request, respond) => {
      newChatReads += 1;
      return respond();
    },
  });
  server.use(
    http.post("*/api/review/action", async () => {
      await answerLands;
      return HttpResponse.json({
        approved_count: 1,
        rejected_count: 0,
        failed_count: 0,
        awaiting_other_cards: false,
      });
    }),
    http.get(`*/api/review/session/${CHAT}`, () => {
      cardReads += 1;
      return HttpResponse.json([]);
    }),
    http.get("*/api/round-trip", () => HttpResponse.json({})),
    http.get("*/api/review/session/new-chat/answered", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/review/session/new-chat", () => HttpResponse.json([])),
    http.post("*/api/chat/sessions", () =>
      HttpResponse.json(
        getPostV2CreateSessionResponseMock200({
          id: "new-chat",
          organization_id: ACME.id,
          team_id: null,
        }),
      ),
    ),
  );
  await user.click(within(panel).getByRole("button", { name: "Approve" }));
  await user.click(within(panel).getByRole("button", { name: "New task" }));
  await within(panel).findByText("What can I do for you?");
  const composer = within(panel).getByPlaceholderText("Message Maria…");
  await waitFor(() => expect(composer).toHaveProperty("disabled", false));
  await user.type(composer, "Something else{enter}");
  await newChat.whenSettled();
  const [cardReadsBefore, newChatReadsBefore] = [cardReads, newChatReads];

  vi.useFakeTimers({
    toFake: ["setTimeout", "clearTimeout"],
    shouldAdvanceTime: true,
  });
  landAnswer();

  // The answered card reads its own list once more, and is then done.
  await waitFor(() => expect(cardReads).toBeGreaterThan(cardReadsBefore));
  // A search for the reply would read the chat at once, then every half
  // second. Each round jumps past that and sees a request of its own through,
  // so a read has had its turn however slow the machine is.
  for (let round = 0; round < 5; round++) {
    await act(() => vi.advanceTimersByTimeAsync(1_000));
    await act(() => fetch("http://localhost:3000/api/round-trip"));
  }
  expect(newChatReads).toBe(newChatReadsBefore);
});

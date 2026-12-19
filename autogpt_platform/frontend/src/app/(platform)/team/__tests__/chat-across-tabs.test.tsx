import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import { useCopilotStreamStore } from "@/app/(platform)/copilot/copilotStreamStore";
import {
  markKickoffDone,
  markKickoffPending,
} from "@/app/(platform)/copilot/expertKickoff";
import { getGetV2GetSessionMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetExpertOnboardingMockHandler200,
  getListExpertCredentialsMockHandler,
  getListExpertPodsMockHandler,
  getListExpertSetupItemsMockHandler,
  getListExpertsMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { ActiveStreamInfo } from "@/app/api/__generated__/models/activeStreamInfo";
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { SessionDetailResponseMessagesItem } from "@/app/api/__generated__/models/sessionDetailResponseMessagesItem";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import {
  assistantTextChunks,
  copilotResumeHandler,
  createStreamHold,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import type { UIMessageChunk } from "ai";
import { http, ws } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";
import TeamPage from "../page";

vi.mock("@/lib/auth/actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token" }),
}));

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

vi.mock("framer-motion", async (importActual) => {
  const actual = await importActual<typeof import("framer-motion")>();
  return { ...actual, useReducedMotion: () => true };
});

const USER_ID = "user-1";
const SESSION_ID = "session-zara-setup";
const NEW_REPLY = "Budget is ten thousand";
// A read of the thread plus a render of up to 50 rows, on a busy runner.
const SHOWN = { timeout: 10_000 };
const TEST_TIMEOUT = 30_000;

const backendSocket = ws.link("ws://localhost:8001/ws");

function hired(id: string, name: string, role: string): Expert {
  return {
    id,
    name,
    avatar_url: null,
    role,
    bio: null,
    skills: [],
    tagline: null,
    identity: `You are ${name}.`,
    voice_preferences: "Warm, concise, and direct.",
    boundaries: "Never invent customer evidence.",
    protected_soul_rules: [],
    is_template: false,
    source_template_id: null,
    is_archived: false,
    workflows: [],
  };
}

const ZARA = hired("expert-zara", "Zara", "GTM Strategist");
const DANIEL = hired("expert-daniel", "Daniel", "Sales Lead");

function row(
  sequence: number,
  role: "user" | "assistant",
  content: string,
): SessionDetailResponseMessagesItem {
  return {
    id: `db-${sequence}`,
    role,
    content,
    sequence,
    created_at: new Date(
      Date.UTC(2026, 8, 27, 18) + sequence * 1000,
    ).toISOString(),
    tool_call_id: null,
    tool_calls: null,
    duration_ms: null,
    metadata: null,
  };
}

function turn(sequence: number, question: string, answer: string) {
  return [
    row(sequence, "user", question),
    row(sequence + 1, "assistant", answer),
  ];
}

function turns(first: number, last: number) {
  const rows: SessionDetailResponseMessagesItem[] = [];
  for (let sequence = first; sequence < last; sequence += 2) {
    rows.push(
      ...turn(sequence, `Question ${sequence}`, `Answer ${sequence + 1}`),
    );
  }
  return rows;
}

// The session endpoint returns a thread's latest 50 rows. Once a thread is
// longer than that, another tab's turn slides the window instead of growing
// it, so the refetched thread is newer but no longer.
const THREADS = [
  {
    name: "a short thread",
    lastShown: "Here is the plan",
    before: turn(1, "Plan my launch", "Here is the plan"),
    after: [
      ...turn(1, "Plan my launch", "Here is the plan"),
      ...turn(3, "Now the budget", NEW_REPLY),
    ],
  },
  {
    name: "a thread past the 50-row window",
    lastShown: "Answer 60",
    before: turns(11, 60),
    after: [...turns(13, 60), ...turn(61, "Now the budget", NEW_REPLY)],
  },
];

const KEEP_GOING_NOTE =
  "Keep going: pick the task up from the checkpoint above.";

// A turn the backend starts on its own has no prompt row: the switch to
// building mode, or a task picked back up with Keep going. Its rows follow the
// answer above it, and only the time the turn started tells them apart.
const PICKED_UP_TURNS = [
  {
    name: "part of it saved",
    saved: [row(3, "assistant", "Pulling the budget sheet")],
    startedAt: "2026-09-27T18:00:03Z",
    kept: ["Plan my launch", "Here is the plan"],
    replayed: ["Pulling the budget sheet", NEW_REPLY],
  },
  {
    // Keep going saves its note before the turn starts.
    name: "nothing of it saved yet",
    saved: [
      row(3, "assistant", `[__COPILOT_SYSTEM_e3b0__] ${KEEP_GOING_NOTE}`),
    ],
    startedAt: "2026-09-27T18:00:04Z",
    kept: ["Plan my launch", "Here is the plan", KEEP_GOING_NOTE],
    replayed: [NEW_REPLY],
  },
];

/** What a resume streams for a turn: its text, part by part. */
function replayOf(texts: string[]): UIMessageChunk[] {
  return [
    { type: "start", messageId: "picked-up-turn" },
    { type: "start-step" },
    ...texts.flatMap((text, index): UIMessageChunk[] => {
      const id = `picked-up-${index}`;
      return [
        { type: "text-start", id },
        { type: "text-delta", id, delta: text },
        { type: "text-end", id },
      ];
    }),
    { type: "finish-step" },
    { type: "finish" },
  ];
}

/** A row as saved with the time its turn took. */
function timed(item: SessionDetailResponseMessagesItem, durationMs: number) {
  return { ...item, duration_ms: durationMs };
}

/** The thread as the server has it now; another tab's turn changes it. */
function serveThread(
  messages: SessionDetailResponseMessagesItem[],
  activeStream: ActiveStreamInfo | null = null,
) {
  server.use(
    getGetV2GetSessionMockHandler200({
      id: SESSION_ID,
      created_at: "2026-09-27T18:00:00Z",
      updated_at: "2026-09-27T18:01:00Z",
      user_id: USER_ID,
      expert_id: ZARA.id,
      messages,
      active_stream: activeStream,
    }),
  );
}

const STREAM_URL = `${TEST_BACKEND_BASE_URL}/api/internal/chat/sessions/${SESSION_ID}/stream`;

// Matches production: a minute of freshness, so only the drawer's own
// options decide whether a cached thread is trusted.
function productionLikeClient() {
  return new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
}

async function openChatWith(
  user: ReturnType<typeof userEvent.setup>,
  name: string,
) {
  let card = screen.getByRole("link", { name: `View ${name}` }).parentElement;
  while (card && !within(card).queryByRole("button", { name: "Chat" })) {
    card = card.parentElement;
  }
  await user.click(within(card!).getByRole("button", { name: "Chat" }));
  return screen.findByRole("complementary", { name: `Chat with ${name}` });
}

/** The browser fires this at the document when the tab comes back to the
 *  front, and it bubbles to the window, where the query client listens. */
function bringTabToFront() {
  act(() => {
    document.dispatchEvent(new Event("visibilitychange", { bubbles: true }));
  });
}

/** Waits for the resume to draw `text`, then checks it is on screen once. */
async function expectReplayedOnce(panel: HTMLElement, text: string) {
  const savedRow = `[data-message-id^="${SESSION_ID}-seq-"]`;
  await waitFor(
    () =>
      expect(
        within(panel)
          .getAllByText(text)
          .some((element) => !element.closest(savedRow)),
      ).toBe(true),
    SHOWN,
  );
  expect(within(panel).getAllByText(text)).toHaveLength(1);
}

beforeEach(() => {
  window.localStorage.clear();
  resetCopilotChatRegistry();
  useCopilotStreamStore.getState().resetAll();
  useAuthStore.setState({
    user: { id: USER_ID, email: "zara-owner@example.com", user_metadata: {} },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  // Both experts were onboarded before; Zara's setup questions still wait in
  // her thread, which is what opening her chat shows.
  for (const expert of [ZARA, DANIEL]) {
    markKickoffDone(USER_ID, expert.id, markKickoffPending(USER_ID, expert.id));
  }
  server.use(
    backendSocket.addEventListener("connection", () => {}),
    getListExpertsMockHandler([ZARA, DANIEL]),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getListExpertPodsMockHandler([]),
    getListExpertCredentialsMockHandler([]),
    getListExpertSetupItemsMockHandler([]),
    getGetV1ListProvidersMockHandler([]),
    getGetExpertOnboardingMockHandler200(({ params }) =>
      params.expertId === ZARA.id ? { session_id: SESSION_ID } : null,
    ),
  );
});

afterEach(() => {
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

describe("TeamPage chat across browser tabs", () => {
  test.each(THREADS)(
    "switching to another expert and back shows what another tab saved meanwhile ($name)",
    async ({ lastShown, before, after }) => {
      const user = userEvent.setup();
      serveThread(before);
      render(<TeamPage />, { queryClient: productionLikeClient() });
      await screen.findByRole("link", { name: "View Zara" });

      const firstOpen = await openChatWith(user, "Zara");
      expect(
        await within(firstOpen).findByText(lastShown, {}, SHOWN),
      ).toBeDefined();
      expect(within(firstOpen).queryByText(NEW_REPLY)).toBeNull();

      serveThread(after);
      await openChatWith(user, "Daniel");
      await waitFor(() =>
        expect(
          screen.queryByRole("complementary", { name: "Chat with Zara" }),
        ).toBeNull(),
      );
      const reopened = await openChatWith(user, "Zara");

      expect(
        await within(reopened).findByText(NEW_REPLY, {}, SHOWN),
      ).toBeDefined();
    },
    TEST_TIMEOUT,
  );

  test.each(THREADS)(
    "an open chat shows what another tab saved once its tab is back in front ($name)",
    async ({ lastShown, before, after }) => {
      const user = userEvent.setup();
      serveThread(before);
      render(<TeamPage />, { queryClient: productionLikeClient() });
      await screen.findByRole("link", { name: "View Zara" });

      const panel = await openChatWith(user, "Zara");
      expect(
        await within(panel).findByText(lastShown, {}, SHOWN),
      ).toBeDefined();
      expect(within(panel).queryByText(NEW_REPLY)).toBeNull();

      serveThread(after);
      bringTabToFront();

      expect(
        await within(panel).findByText(NEW_REPLY, {}, SHOWN),
      ).toBeDefined();
    },
    TEST_TIMEOUT,
  );

  test(
    "labels a turn another tab saved with its own time, not this tab's last turn's",
    async () => {
      const user = userEvent.setup();
      const plan = turn(1, "Plan my launch", "Here is the plan");
      serveThread(plan);
      render(<TeamPage />, { queryClient: productionLikeClient() });
      await screen.findByRole("link", { name: "View Zara" });
      const panel = await openChatWith(user, "Zara");
      await within(panel).findByText("Here is the plan", {}, SHOWN);

      // This tab's own turn takes 24 seconds.
      const ownTurn = createStreamHold(3);
      let ownTurnStarted = false;
      server.use(
        http.post(STREAM_URL, ({ request }) => {
          ownTurnStarted = true;
          return streamSseResponse(assistantTextChunks("Checklist ready"), {
            hold: ownTurn.hold,
            abortSignal: request.signal,
          });
        }),
      );
      const composer = within(panel).getByPlaceholderText("Message Zara…");
      await waitFor(() => expect(composer).toHaveProperty("disabled", false));
      await user.type(composer, "Draft the checklist{Enter}");
      await waitFor(() => expect(ownTurnStarted).toBe(true));
      const now = Date.now.bind(Date);
      const clock = vi
        .spyOn(Date, "now")
        .mockImplementation(() => now() + 24_000);
      onTestFinished(() => clock.mockRestore());
      const own = [
        ...plan,
        row(3, "user", "Draft the checklist"),
        timed(row(4, "assistant", "Checklist ready"), 24_000),
      ];
      serveThread(own);
      ownTurn.release();
      await waitFor(
        () =>
          expect(
            panel.querySelector(`[data-message-id="${SESSION_ID}-seq-4"]`),
          ).not.toBeNull(),
        SHOWN,
      );

      // Another tab's turn took 13 seconds.
      serveThread([
        ...own,
        row(5, "user", "Now the budget"),
        timed(row(6, "assistant", NEW_REPLY), 12_987),
      ]);
      bringTabToFront();

      expect(
        await within(panel).findByText(NEW_REPLY, {}, SHOWN),
      ).toBeDefined();
      expect(
        await within(panel).findByText("Done in 13s", {}, SHOWN),
      ).toBeDefined();
      expect(within(panel).getAllByText(/^Done in/)).toHaveLength(1);
    },
    TEST_TIMEOUT,
  );

  test(
    "an open chat follows a turn another tab is still running, below that tab's prompt",
    async () => {
      const user = userEvent.setup();
      const plan = turn(1, "Plan my launch", "Here is the plan");
      serveThread(plan);
      render(<TeamPage />, { queryClient: productionLikeClient() });
      await screen.findByRole("link", { name: "View Zara" });
      const panel = await openChatWith(user, "Zara");
      await within(panel).findByText("Here is the plan", {}, SHOWN);

      // Another tab asked about the budget, and its answer is still coming.
      const answer = createStreamHold(4);
      server.use(
        copilotResumeHandler({
          baseUrl: TEST_BACKEND_BASE_URL,
          sessionId: SESSION_ID,
          chunks: assistantTextChunks(NEW_REPLY),
          hold: answer.hold,
        }),
      );
      serveThread(
        [
          ...plan,
          row(3, "user", "Now the budget"),
          row(4, "assistant", "Pulling the budget sheet"),
        ],
        {
          turn_id: "turn-other-tab",
          last_message_id: "0-0",
          started_at: "2026-09-27T18:00:03Z",
        },
      );
      bringTabToFront();

      expect(
        await within(panel).findByText(NEW_REPLY, {}, SHOWN),
      ).toBeDefined();
      expect(within(panel).getByText("Here is the plan")).toBeDefined();
      expect(within(panel).getByText("Now the budget")).toBeDefined();

      serveThread([...plan, ...turn(3, "Now the budget", NEW_REPLY)]);
      answer.release();

      await waitFor(
        () =>
          expect(
            panel.querySelector(`[data-message-id="${SESSION_ID}-seq-4"]`),
          ).not.toBeNull(),
        SHOWN,
      );
      expect(within(panel).getAllByText(NEW_REPLY)).toHaveLength(1);
      expect(within(panel).getByText("Here is the plan")).toBeDefined();
      expect(within(panel).getByText("Now the budget")).toBeDefined();
    },
    TEST_TIMEOUT,
  );

  test.each(PICKED_UP_TURNS)(
    "an open chat keeps the answer above a turn picked back up without a prompt ($name)",
    async ({ saved, startedAt, kept, replayed }) => {
      const user = userEvent.setup();
      const plan = turn(1, "Plan my launch", "Here is the plan");
      serveThread(plan);
      render(<TeamPage />, { queryClient: productionLikeClient() });
      await screen.findByRole("link", { name: "View Zara" });
      const panel = await openChatWith(user, "Zara");
      await within(panel).findByText("Here is the plan", {}, SHOWN);

      const chunks = replayOf(replayed);
      const turnEnd = createStreamHold(chunks.length - 2);
      server.use(
        copilotResumeHandler({
          baseUrl: TEST_BACKEND_BASE_URL,
          sessionId: SESSION_ID,
          chunks,
          hold: turnEnd.hold,
        }),
      );
      serveThread([...plan, ...saved], {
        turn_id: "turn-picked-up",
        last_message_id: "0-0",
        started_at: startedAt,
      });
      bringTabToFront();

      // The resume redraws only the running turn, so what came before it
      // stays on screen while it streams.
      for (const text of replayed) await expectReplayedOnce(panel, text);
      for (const text of kept) {
        expect(within(panel).getAllByText(text)).toHaveLength(1);
      }

      serveThread([...plan, ...saved, row(4, "assistant", NEW_REPLY)]);
      turnEnd.release();

      await waitFor(
        () =>
          expect(
            panel.querySelector(`[data-message-id="${SESSION_ID}-seq-4"]`),
          ).not.toBeNull(),
        SHOWN,
      );
      for (const text of [...kept, ...replayed]) {
        expect(within(panel).getAllByText(text)).toHaveLength(1);
      }
    },
    TEST_TIMEOUT,
  );
});

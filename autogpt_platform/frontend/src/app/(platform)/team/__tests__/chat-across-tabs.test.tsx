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
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { SessionDetailResponseMessagesItem } from "@/app/api/__generated__/models/sessionDetailResponseMessagesItem";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { ws } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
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

/** The thread as the server has it now; another tab's turn changes it. */
function serveThread(messages: SessionDetailResponseMessagesItem[]) {
  server.use(
    getGetV2GetSessionMockHandler200({
      id: SESSION_ID,
      created_at: "2026-09-27T18:00:00Z",
      updated_at: "2026-09-27T18:01:00Z",
      user_id: USER_ID,
      expert_id: ZARA.id,
      messages,
      active_stream: null,
    }),
  );
}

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
});

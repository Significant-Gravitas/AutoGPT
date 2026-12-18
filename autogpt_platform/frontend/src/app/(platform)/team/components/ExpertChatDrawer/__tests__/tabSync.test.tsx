import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import { useCopilotStreamStore } from "@/app/(platform)/copilot/copilotStreamStore";
import {
  getGetV2GetSessionMockHandler200,
  getGetV2ListSessionsMockHandler200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import type { SessionDetailResponseMessagesItem } from "@/app/api/__generated__/models/sessionDetailResponseMessagesItem";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { act } from "@testing-library/react";
import { ws } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { ExpertChatDrawer } from "../ExpertChatDrawer";

const USER_ID = "user-1";
const EXPERT_ID = "3f8b0f7e-9f30-4a3b-a6a1-000000000001";
const SESSION_ID = "session-zara-tabs";
const WAIT_MS = 3_000;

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

const backendSocket = ws.link("ws://localhost:8001/ws");

const ZARA = {
  expertId: EXPERT_ID,
  name: "Zara",
  role: "GTM Strategist",
  avatarUrl: null,
};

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
    created_at: `2026-09-27T18:00:0${sequence}Z`,
    tool_call_id: null,
    tool_calls: null,
    duration_ms: null,
    metadata: null,
  };
}

const FIRST_TURN = [
  row(1, "user", "Plan my launch"),
  row(2, "assistant", "Here is the plan"),
];
const SECOND_TURN = [
  ...FIRST_TURN,
  row(3, "user", "Now the budget"),
  row(4, "assistant", "Budget is ten thousand"),
];

function serveSession(messages: SessionDetailResponseMessagesItem[]) {
  server.use(
    getGetV2ListSessionsMockHandler200({
      sessions: [
        {
          id: SESSION_ID,
          created_at: "2026-09-27T18:00:00Z",
          updated_at: "2026-09-27T18:01:00Z",
          is_processing: false,
          expert_id: EXPERT_ID,
        },
      ],
      total: 1,
    }),
    getGetV2GetSessionMockHandler200({
      id: SESSION_ID,
      created_at: "2026-09-27T18:00:00Z",
      updated_at: "2026-09-27T18:01:00Z",
      user_id: USER_ID,
      expert_id: EXPERT_ID,
      messages,
      active_stream: null,
    }),
  );
}

// Matches production: a minute of freshness, so only the hook's own options
// decide whether a cached thread is trusted.
function productionLikeClient() {
  return new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
}

function drawer() {
  return (
    <ExpertChatDrawer target={ZARA} onClose={() => {}} resumeLatest={true} />
  );
}

beforeEach(() => {
  window.localStorage.clear();
  useCopilotStreamStore.getState().resetAll();
  server.use(backendSocket.addEventListener("connection", () => {}));
  useAuthStore.setState({
    user: { id: USER_ID, email: "zara-owner@example.com", user_metadata: {} },
    isUserLoading: false,
    hasLoadedUser: true,
  });
});

afterEach(() => {
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

describe("ExpertChatDrawer across browser tabs", () => {
  test("coming back to an expert shows messages another tab saved meanwhile", async () => {
    const queryClient = productionLikeClient();
    serveSession(FIRST_TURN);
    const first = render(drawer(), { queryClient });
    expect(await screen.findByText("Here is the plan")).toBeDefined();
    first.unmount();

    serveSession(SECOND_TURN);
    render(drawer(), { queryClient });

    expect(
      await screen.findByText(
        "Budget is ten thousand",
        {},
        { timeout: WAIT_MS },
      ),
    ).toBeDefined();
    expect(screen.getByText("Here is the plan")).toBeDefined();
  });

  test("an open chat catches up when its tab regains focus", async () => {
    const queryClient = productionLikeClient();
    serveSession(FIRST_TURN);
    render(drawer(), { queryClient });
    expect(await screen.findByText("Here is the plan")).toBeDefined();

    serveSession(SECOND_TURN);
    act(() => {
      document.dispatchEvent(new Event("visibilitychange"));
      window.dispatchEvent(new Event("focus"));
    });

    await waitFor(
      () => expect(screen.queryByText("Budget is ten thousand")).not.toBeNull(),
      { timeout: WAIT_MS },
    );
    expect(screen.getByText("Here is the plan")).toBeDefined();
  });
});

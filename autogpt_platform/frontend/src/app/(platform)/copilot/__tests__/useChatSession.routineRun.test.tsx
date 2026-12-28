import { useCopilotUIStore } from "../store";
import { useChatSession } from "../useChatSession";
import { server } from "@/mocks/mock-server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

const SESSIONS_URL = "http://localhost:3000/api/proxy/api/chat/sessions";

vi.mock(
  "@/app/api/__generated__/endpoints/chat/chat",
  async (importOriginal) => ({
    ...(await importOriginal<
      typeof import("@/app/api/__generated__/endpoints/chat/chat")
    >()),
    useGetV2ListChatTransports: () => ({
      data: {
        status: 200,
        data: {
          transports: [
            {
              auth_provider: "platform",
              credential_id: null,
              label: "AutoGPT Platform",
              available: true,
              default: true,
            },
          ],
        },
      },
      isError: false,
    }),
  }),
);

function openChat(sessionId?: string) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });

  function TestProviders({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={queryClient}>
        <NuqsTestingAdapter
          searchParams={sessionId ? { sessionId } : {}}
          hasMemory
        >
          {children}
        </NuqsTestingAdapter>
      </QueryClientProvider>
    );
  }

  return renderHook(() => useChatSession({}), { wrapper: TestProviders });
}

function answer(isRun: boolean, metadata: Record<string, unknown> = {}) {
  let release: () => void = () => {};
  const released = new Promise<void>((resolve) => (release = resolve));
  server.use(
    http.get(`${SESSIONS_URL}/session-1`, async () => {
      await released;
      return HttpResponse.json({
        id: "session-1",
        created_at: "2026-12-27T09:00:00Z",
        updated_at: "2026-12-27T09:00:00Z",
        user_id: "user-1",
        metadata: { dry_run: false, team_routine_run: isRun, ...metadata },
        chat_status: "idle",
        messages: [],
        active_stream: null,
        has_more_messages: false,
        oldest_sequence: null,
        total_prompt_tokens: 0,
        total_completion_tokens: 0,
      });
    }),
  );
  return release;
}

afterEach(() => useCopilotUIStore.setState({ chatBegunHere: null }));

describe("whether a chat may be a run of a routine", () => {
  it.each([true, false])(
    "is yes until the chat is read, then what it says: %s",
    async (isRun) => {
      const release = answer(isRun);
      const { result } = openChat("session-1");

      try {
        expect(result.current.mayBeRoutineRun).toBe(true);
        expect(result.current.isRoutineRun).toBe(false);
      } finally {
        release();
      }
      await waitFor(() =>
        expect(result.current.sessionView?.id).toBe("session-1"),
      );
      expect(result.current.mayBeRoutineRun).toBe(isRun);
      expect(result.current.isRoutineRun).toBe(isRun);
    },
  );

  it("is no for a chat that hasn't begun, and for one begun here", async () => {
    const release = answer(false);
    server.use(
      http.post(SESSIONS_URL, () =>
        HttpResponse.json({
          id: "session-1",
          created_at: "2026-12-27T09:00:00Z",
          user_id: "user-1",
          metadata: { dry_run: false },
        }),
      ),
    );
    const { result } = openChat();
    expect(result.current.mayBeRoutineRun).toBe(false);

    try {
      await act(async () => {
        await result.current.createSession();
      });
      expect(result.current.sessionId).toBe("session-1");
      expect(result.current.sessionView).toBeNull();
      expect(result.current.mayBeRoutineRun).toBe(false);
      // The page mounts the chat anew once it has an id.
      const remounted = openChat("session-1").result;
      expect(remounted.current.sessionView).toBeNull();
      expect(remounted.current.mayBeRoutineRun).toBe(false);
    } finally {
      release();
    }
  });
});

describe("whether a chat is with a team's Expert", () => {
  it.each([true, false])(
    "is no until the chat is read, then what it says: %s",
    async (teamExpert) => {
      const release = answer(false, { team_expert: teamExpert });
      const { result } = openChat("session-1");

      try {
        expect(result.current.isTeamExpertChat).toBe(false);
      } finally {
        release();
      }
      await waitFor(() =>
        expect(result.current.sessionView?.id).toBe("session-1"),
      );
      expect(result.current.isTeamExpertChat).toBe(teamExpert);
    },
  );
});

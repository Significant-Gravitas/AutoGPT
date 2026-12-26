import type { SessionDetailResponse } from "@/app/api/__generated__/models/sessionDetailResponse";
import type { SessionDetailResponseMessagesItem } from "@/app/api/__generated__/models/sessionDetailResponseMessagesItem";
import { server } from "@/mocks/mock-server";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { installLiveSocket } from "@/tests/integrations/live-socket";
import type { FakeWebSocket } from "@/lib/autogpt-server-api/__tests__/websocket-fake";
import { act, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import { getTurnRuntime } from "../stream/turnRuntime";
import { persistedPromptId } from "../stream/turnTail";
import { CANCELLED_MARKER } from "../useCopilotStop";
import {
  renderHost,
  resetChatRuntimes,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  typeAndSend,
} from "./sse-helpers";

// The same chat open in two tabs: this page is one of them, and the other
// tab's turns reach it only as rows the session GET returns (#17355).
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
vi.mock("../helpers", async (importActual) => {
  const actual = await importActual<typeof import("../helpers")>();
  return {
    ...actual,
    getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
  };
});
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: USER_ID },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
vi.mock("@/lib/auth/actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token" }),
}));
vi.mock("@/services/feature-flags/use-get-flag", () => ({
  Flag: {
    CHAT_MODE_OPTION: "CHAT_MODE_OPTION",
    COPILOT_STREAM_RUNTIME: "copilot-stream-runtime",
  },
  useGetFlag: (flag: string) => flag === "copilot-stream-runtime",
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({ isPaymentEnabled: false, isResolved: true }),
}));

const USER_ID = "test-user";
const STREAM = `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`;
const LIMA = "Reply with exactly one word: lima";
const MIKE = "Reply with exactly one word: mike";
const NOVEMBER = "Reply with exactly one word: november";
// A turn's rows are read half a second after its finish, and a busy runner
// can take seconds more to read and render them.
const SETTLED = { timeout: 10_000 };
// Above two SETTLED waits, so a slow runner fails on the transcript, not
// on the generic test timeout.
const TEST_TIMEOUT = { timeout: 25_000 };

type Row = SessionDetailResponseMessagesItem;

let rows: Row[] = [];
// The session GET returns the latest this-many rows, as its window does.
let windowSize: number | null = null;
// Session GETs fail while this is above zero; each one takes one.
let failingReads = 0;
let reads = 0;

function resetStores() {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
  window.localStorage.clear();
}

beforeEach(() => {
  resetStores();
  rows = [];
  windowSize = null;
  failingReads = 0;
  reads = 0;
  store("user", LIMA);
  store("assistant", "Lima.");
});

afterEach(() => {
  resetStores();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it(
  "a send from a tab that missed the other tab's turn shows that turn above its own, without a reload",
  TEST_TIMEOUT,
  async () => {
    await openChat();

    // The other tab's turn ends while this one is idle; no word of it arrives.
    otherTabSends(MIKE, "Mike.");
    answerSends("November.");
    await typeAndSend(NOVEMBER);

    await waitFor(
      () =>
        expect(transcript()).toEqual([
          `user: ${LIMA}`,
          "assistant: Lima.",
          `user: ${MIKE}`,
          "assistant: Mike.",
          `user: ${NOVEMBER}`,
          "assistant: November.",
        ]),
      SETTLED,
    );
  },
);

it(
  "an idle chat shows a turn the other tab ended once the server says so",
  TEST_TIMEOUT,
  async () => {
    const socket = await openChat();

    otherTabSends(MIKE, "Mike.");
    await turnEnded(socket);

    await waitFor(
      () =>
        expect(transcript()).toEqual([
          `user: ${LIMA}`,
          "assistant: Lima.",
          `user: ${MIKE}`,
          "assistant: Mike.",
        ]),
      SETTLED,
    );
  },
);

it(
  "an idle chat shows a turn the other tab ended while the live connection was down, once it is back",
  TEST_TIMEOUT,
  async () => {
    const live = installLiveSocket();
    const socket = await openChat(live);

    // The turn's end was said while the connection was down.
    await live.drop(socket);
    otherTabSends(MIKE, "Mike.");
    await live.acceptNext();
    await live.caughtUp();

    await waitFor(
      () =>
        expect(transcript()).toEqual([
          `user: ${LIMA}`,
          "assistant: Lima.",
          `user: ${MIKE}`,
          "assistant: Mike.",
        ]),
      SETTLED,
    );
  },
);

it(
  "an idle tab shows the partial answer saved after a slow Stop in another tab",
  TEST_TIMEOUT,
  async () => {
    const socket = await openChat();
    store("user", MIKE);
    await act(async () =>
      socket.receive({
        method: "notification",
        data: {
          type: "copilot_completion",
          event: "session_completed",
          session_id: TEST_SESSION_ID,
          status: "failed",
          cancelled: true,
          turn_id: "stopped-turn",
        },
      }),
    );
    const before = [`user: ${LIMA}`, "assistant: Lima.", `user: ${MIKE}`];
    await waitFor(() => expect(transcript()).toEqual(before), SETTLED);

    store("assistant", "Mik");
    store("assistant", CANCELLED_MARKER);
    const refresh = {
      type: "copilot_refresh",
      event: "stopped_turn_saved",
      turn_id: "stopped-turn",
    };
    const reread = vi.spyOn(getTurnRuntime(TEST_SESSION_ID), "rereadIfIdle");
    async function notifySaved(sessionID: string) {
      await act(async () =>
        socket.receive({
          method: "notification",
          data: { ...refresh, session_id: sessionID },
        }),
      );
    }
    await notifySaved("another-session");
    expect(reread).not.toHaveBeenCalled();
    await notifySaved(TEST_SESSION_ID);
    expect(reread).toHaveBeenCalled();
    await waitFor(
      () => expect(transcript()).toEqual([...before, "assistant: Mik"]),
      SETTLED,
    );
    act(() => {
      reread.mockClear();
      window.dispatchEvent(new Event("focus"));
      expect(reread).not.toHaveBeenCalled();
    });
  },
);

it(
  "keeps retrying a newer Stop after an older save hint arrives",
  TEST_TIMEOUT,
  async () => {
    const socket = await openChat();
    const reread = vi
      .spyOn(getTurnRuntime(TEST_SESSION_ID), "rereadIfIdle")
      .mockImplementation(() => {});
    function notify(data: Record<string, unknown>) {
      socket.receive({
        method: "notification",
        data: { session_id: TEST_SESSION_ID, ...data },
      });
    }
    let readSucceeded = false;
    const track = vi
      .spyOn(getTurnRuntime(TEST_SESSION_ID), "trackSessionRead")
      .mockReturnValue(() => readSucceeded);
    vi.useFakeTimers();
    try {
      act(() => {
        notify({
          type: "copilot_completion",
          event: "session_completed",
          cancelled: true,
          turn_saved: true,
          turn_id: "already-saved",
        });
        readSucceeded = true;
        window.dispatchEvent(new Event("focus"));
        vi.advanceTimersByTime(15_000);
      });
      expect(reread).toHaveBeenCalledTimes(1);
      reread.mockClear();
      readSucceeded = false;
      act(() => {
        notify({
          type: "copilot_refresh",
          event: "stopped_turn_saved",
          turn_id: "reordered",
        });
        notify({
          type: "copilot_completion",
          event: "session_completed",
          cancelled: true,
          turn_id: "reordered",
        });
        // Both immediate reads failed. Focus retries until one succeeds.
        window.dispatchEvent(new Event("focus"));
        readSucceeded = true;
        vi.advanceTimersByTime(15_000);
        window.dispatchEvent(new Event("focus"));
      });
      expect(reread).toHaveBeenCalledTimes(3);
      reread.mockClear();
      readSucceeded = false;
      act(() => {
        notify({
          type: "copilot_refresh",
          event: "stopped_turn_saved",
          turn_id: "missed-completion",
        });
        vi.advanceTimersByTime(10_000);
        readSucceeded = true;
        window.dispatchEvent(new Event("focus"));
      });
      expect(reread).toHaveBeenCalledTimes(2);
      act(() => {
        notify({
          type: "copilot_completion",
          event: "session_completed",
          cancelled: true,
          turn_id: "new",
        });
        notify({
          type: "copilot_completion",
          event: "session_completed",
          cancelled: true,
          turn_id: "old",
        });
        notify({
          type: "copilot_refresh",
          event: "stopped_turn_saved",
          turn_id: "old",
        });
        notify({
          type: "copilot_completion",
          event: "session_completed",
          turn_id: "old",
          cancelled: false,
        });
      });
      // A successful read after the older save can precede the newer write.
      readSucceeded = true;
      reread.mockClear();
      act(() => {
        vi.advanceTimersByTime(10_000);
      });
      expect(reread).toHaveBeenCalledTimes(1);
      act(() => {
        vi.advanceTimersByTime(30_000);
      });
      expect(reread).toHaveBeenCalledTimes(2);
      // The first turn never delivered its save hint. Exhaust its timers,
      // then miss a different turn's completion while disconnected.
      act(() => {
        vi.advanceTimersByTime(600_000);
      });
      readSucceeded = false;
      reread.mockClear();
      act(() => {
        notify({
          type: "copilot_refresh",
          event: "stopped_turn_saved",
          turn_id: "later",
        });
        vi.advanceTimersByTime(10_000);
      });
      expect(reread).toHaveBeenCalledTimes(2);
      act(() => {
        notify({
          type: "copilot_refresh",
          event: "stopped_turn_saved",
          turn_id: "new",
        });
      });
      reread.mockClear();
      act(() => {
        vi.advanceTimersByTime(60_000);
        window.dispatchEvent(new Event("focus"));
      });
      expect(reread).toHaveBeenCalledTimes(3);
      readSucceeded = true;
      reread.mockClear();
      act(() => {
        window.dispatchEvent(new Event("focus"));
        vi.advanceTimersByTime(120_000);
      });
      expect(reread).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
      track.mockRestore();
      reread.mockRestore();
    }
  },
);

it(
  "recovers a missing post-save notification when the stopped chat regains focus",
  TEST_TIMEOUT,
  async () => {
    const socket = await openChat();
    store("user", MIKE);
    await act(async () =>
      socket.receive({
        method: "notification",
        data: {
          type: "copilot_completion",
          event: "session_completed",
          session_id: TEST_SESSION_ID,
          status: "failed",
          cancelled: true,
          turn_id: "stopped-turn",
        },
      }),
    );
    const before = [`user: ${LIMA}`, "assistant: Lima.", `user: ${MIKE}`];
    await waitFor(() => expect(transcript()).toEqual(before), SETTLED);
    store("assistant", "Mik");
    store("assistant", CANCELLED_MARKER);
    const reread = vi.spyOn(getTurnRuntime(TEST_SESSION_ID), "rereadIfIdle");
    act(() => {
      reread.mockClear();
      window.dispatchEvent(new Event("focus"));
      expect(reread).toHaveBeenCalledTimes(1);
    });
    await waitFor(
      () => expect(transcript()).toEqual([...before, "assistant: Mik"]),
      SETTLED,
    );
  },
);

it(
  "reads the chat again only for a turn that ended in it",
  TEST_TIMEOUT,
  async () => {
    const socket = await openChat();
    const reread = vi.spyOn(getTurnRuntime(TEST_SESSION_ID), "rereadIfIdle");

    await turnEnded(socket, "another-session");
    expect(reread).not.toHaveBeenCalled();

    otherTabSends(MIKE, "Mike.");
    await turnEnded(socket);
    expect(reread).toHaveBeenCalledTimes(1);
    // The read it starts lands before the test ends.
    await waitFor(
      () =>
        expect(transcript()).toEqual([
          `user: ${LIMA}`,
          "assistant: Lima.",
          `user: ${MIKE}`,
          "assistant: Mike.",
        ]),
      SETTLED,
    );
  },
);

it(
  "an idle chat told of the other tab's turn still shows it when the read after the word fails and the server then answers again",
  { timeout: 60_000 },
  async () => {
    const socket = await openChat();
    otherTabSends(MIKE, "Mike.");
    // The read the word starts fails on the network, and so does each of the
    // session query's three retries. At least: the runtime's own retry runs
    // on real backoff, so a slow runner can see it already sent.
    failingReads = 4;
    const before = reads;
    await turnEnded(socket);
    await waitFor(() => expect(reads - before).toBeGreaterThanOrEqual(4), {
      timeout: 20_000,
    });

    // The server answers again from here on; no new word is said.
    await waitFor(
      () =>
        expect(transcript()).toEqual([
          `user: ${LIMA}`,
          "assistant: Lima.",
          `user: ${MIKE}`,
          "assistant: Mike.",
        ]),
      { timeout: 25_000 },
    );
  },
);

it(
  "an idle chat shows the other tab's turn when one read of the session starts right after this tab's own last turn",
  TEST_TIMEOUT,
  async () => {
    const socket = await openChat();
    answerSends("November.");
    await typeAndSend(NOVEMBER);
    // The answer shows as it streams; the turn's own read comes after.
    const runtime = getTurnRuntime(TEST_SESSION_ID);
    await waitFor(
      () =>
        expect(runtime.getSnapshot().segments.at(-1)).toMatchObject({
          kind: "turn",
          reconciled: true,
        }),
      SETTLED,
    );

    // The read holds the other tab's turn and nothing before it.
    windowSize = 2;
    otherTabSends(MIKE, "Mike.");
    await turnEnded(socket);

    await waitFor(
      () =>
        expect(transcript()).toEqual([
          `user: ${LIMA}`,
          "assistant: Lima.",
          `user: ${NOVEMBER}`,
          "assistant: November.",
          `user: ${MIKE}`,
          "assistant: Mike.",
        ]),
      SETTLED,
    );
  },
);

/** Opens this tab on the chat, with the live connection the page keeps. */
async function openChat(live = installLiveSocket()) {
  renderHost({
    sessionResponse: http.get("*/api/chat/sessions/:sessionId", () => {
      reads += 1;
      if (failingReads > 0) {
        failingReads -= 1;
        return HttpResponse.error();
      }
      return HttpResponse.json(session());
    }),
  });
  const socket = await live.acceptNext();
  await waitFor(
    () => expect(transcript()).toEqual([`user: ${LIMA}`, "assistant: Lima."]),
    SETTLED,
  );
  return socket;
}

/** Another tab's whole turn, as the session stores it. */
function otherTabSends(prompt: string, answer: string) {
  store("user", prompt);
  store("assistant", answer);
}

/** This tab's sends: the backend stores the prompt and answer, then streams. */
function answerSends(answer: string) {
  server.use(
    http.post(STREAM, async ({ request }) => {
      const body = (await request.json()) as {
        message: string;
        message_id: string;
      };
      store(
        "user",
        body.message,
        persistedPromptId(USER_ID, TEST_SESSION_ID, body.message_id),
      );
      store("assistant", answer);
      return streamSseResponse(assistantTextChunks(answer), {
        abortSignal: request.signal,
      });
    }),
  );
}

/** What the server says to every tab of the user when a turn ends. */
async function turnEnded(socket: FakeWebSocket, sessionId = TEST_SESSION_ID) {
  await act(async () =>
    socket.receive({
      method: "notification",
      data: {
        type: "copilot_completion",
        event: "session_completed",
        session_id: sessionId,
        status: "completed",
      },
    }),
  );
}

function session(): SessionDetailResponse {
  const shown = windowSize === null ? rows : rows.slice(-windowSize);
  const oldest = shown[0]?.sequence;
  return {
    id: TEST_SESSION_ID,
    created_at: "2026-11-24T00:00:00Z",
    updated_at: "2026-11-24T00:00:00Z",
    user_id: USER_ID,
    chat_status: "idle",
    messages: shown.map((r) => ({ ...r })),
    has_more_messages: shown.length < rows.length,
    oldest_sequence: typeof oldest === "number" ? oldest : null,
    active_stream: null,
    metadata: { dry_run: false, builder_graph_id: null },
    expert_id: null,
    background_pending: false,
  };
}

/** Appends a row to the session, at the next sequence. */
function store(role: "user" | "assistant", content: string, id?: string) {
  const sequence = rows.length;
  rows.push({
    id: id ?? `row-${sequence}`,
    role,
    content,
    tool_call_id: null,
    tool_calls: null,
    sequence,
    duration_ms: null,
    created_at: `2026-11-24T00:00:${String(sequence).padStart(2, "0")}Z`,
    metadata: null,
  });
}

/**
 * Every rendered message, in order, as `role: text`, by the chat's messages
 * each one shows: a bubble also holds its time and its action buttons, and
 * one that shows two messages names both.
 */
function transcript() {
  const texts = rows.map((r) => String(r.content));
  return Array.from(document.querySelectorAll("[data-message-id]")).map(
    (el) => {
      const role = el.classList.contains("is-user") ? "user" : "assistant";
      const shown = el.textContent ?? "";
      const known = texts.filter((text) => shown.includes(text));
      return `${role}: ${known.join(" + ") || shown}`;
    },
  );
}

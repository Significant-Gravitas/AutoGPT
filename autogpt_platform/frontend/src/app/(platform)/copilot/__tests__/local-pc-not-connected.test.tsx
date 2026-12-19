import { getGetV2GetSessionMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler,
  getGetV2GetPendingReviewsForChatSessionMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import type { SessionDetailResponseMessagesItem } from "@/app/api/__generated__/models/sessionDetailResponseMessagesItem";
import { toast } from "@/components/molecules/Toast/use-toast";
import { server } from "@/mocks/mock-server";
import { streamSseResponse } from "@/tests/integrations/copilot-sse";
import * as Sentry from "@sentry/nextjs";
import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { UIMessageChunk } from "ai";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import { getTurnRuntime } from "../stream/turnRuntime";
import { persistedPromptId } from "../stream/turnTail";
import {
  renderHost,
  resetChatRuntimes,
  sessionDetail,
  STREAM_PATHS,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  typeAndSend,
} from "./sse-helpers";

vi.mock("@sentry/nextjs", async (importActual) => {
  const actual = await importActual<typeof import("@sentry/nextjs")>();
  // Most of the SDK is re-exported and is not an own key; inherit it.
  return Object.assign(Object.create(actual), { captureMessage: vi.fn() });
});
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
  return { ...actual, getCopilotAuthHeaders: async () => ({}) };
});
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "test-user" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
const streamPath = vi.hoisted(() => ({ runtime: false }));
vi.mock("@/services/feature-flags/use-get-flag", () => ({
  Flag: {
    CHAT_MODE_OPTION: "CHAT_MODE_OPTION",
    COPILOT_STREAM_RUNTIME: "copilot-stream-runtime",
  },
  useGetFlag: (flag: string) =>
    flag === "copilot-stream-runtime" ? streamPath.runtime : false,
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({ isPaymentEnabled: false, isResolved: true }),
}));
vi.mock("@/components/molecules/Toast/use-toast", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return { ...actual, toast: vi.fn(actual.toast) };
});

const PROMPT = "Tidy up my Downloads folder";
const NOT_CONNECTED =
  "Your Local PC executor isn't connected. Start it on your computer, then try again.";
// What the backend streams for a send whose computer isn't connected, as
// `local_pc_send_e2e_test.py` reads it: setup statuses, the refusal, no reply.
const REFUSED_TURN: UIMessageChunk[] = [
  { type: "data-status", data: { message: "Message received…" } },
  { type: "data-status", data: { message: "Setting up your environment…" } },
  {
    type: "error",
    errorText: `[code:local_pc_executor_unavailable] ${NOT_CONNECTED}`,
  },
  { type: "finish" },
];
// The row the backend saves after the message, for a reload to show.
const SAVED_REFUSAL = `[__COPILOT_RETRYABLE_ERROR_a9c2__] ${NOT_CONNECTED}`;

/** The chat's backend while the computer isn't connected: every send is
 *  saved under the id its message id names, its turn is refused, the refusal
 *  is saved as the turn ends, and the chat reads back what was saved. */
function computerNotConnected(saved: SessionDetailResponseMessagesItem[] = []) {
  const rows = [...saved];
  const sent: string[] = [];
  function save(role: string, content: string, id = `row-${rows.length}`) {
    rows.push({ id, role, content, sequence: rows.length });
  }
  server.use(
    getGetV2GetPendingReviewsForChatSessionMockHandler([]),
    getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler([]),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`,
      async ({ request }) => {
        const { message, message_id } = (await request.json()) as {
          message: string;
          message_id: string;
        };
        sent.push(message);
        save(
          "user",
          message,
          persistedPromptId("test-user", TEST_SESSION_ID, message_id),
        );
        const turn = streamSseResponse(REFUSED_TURN, {
          abortSignal: request.signal,
        });
        const body = turn.body?.pipeThrough(
          new TransformStream({
            flush: () => save("assistant", SAVED_REFUSAL),
          }),
        );
        return new HttpResponse(body, { headers: turn.headers });
      },
    ),
  );
  return {
    sent,
    session: getGetV2GetSessionMockHandler200(() =>
      sessionDetail({ messages: [...rows] }),
    ),
  };
}

function savedChat(sends: number): SessionDetailResponseMessagesItem[] {
  return Array.from({ length: sends }, (_, i) => [
    { id: `row-${2 * i}`, role: "user", content: PROMPT, sequence: 2 * i },
    {
      id: `row-${2 * i + 1}`,
      role: "assistant",
      content: SAVED_REFUSAL,
      sequence: 2 * i + 1,
    },
  ]).flat();
}

function driftReports() {
  return vi
    .mocked(Sentry.captureMessage)
    .mock.calls.filter(([message]) =>
      String(message).startsWith("copilot stream drift"),
    );
}

function turnsNotYetCheckedAgainstTheChat() {
  return getTurnRuntime(TEST_SESSION_ID)
    .getSnapshot()
    .segments.filter((seg) => seg.kind === "turn" && !seg.reconciled).length;
}

function resetStores() {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
  window.localStorage.clear();
}

beforeEach(() => {
  resetStores();
  vi.mocked(toast).mockClear();
  vi.mocked(Sentry.captureMessage).mockClear();
});

afterEach(resetStores);

describe.each(STREAM_PATHS)(
  "a Local PC chat whose computer isn't connected, on the %s path",
  (path) => {
    beforeEach(() => {
      streamPath.runtime = path === "stream runtime";
    });

    it("says in its toast that the computer isn't connected", async () => {
      const backend = computerNotConnected();
      renderHost({ sessionResponse: backend.session });
      await typeAndSend(PROMPT);

      await waitFor(() =>
        expect(toast).toHaveBeenCalledWith(
          expect.objectContaining({
            title: "Your computer isn't connected",
            description: NOT_CONNECTED,
          }),
        ),
      );
    });

    it("shows the card with Try Again after a reload, and Try Again sends the message again", async () => {
      const backend = computerNotConnected(savedChat(1));
      renderHost({ sessionResponse: backend.session });

      expect(
        await screen.findByText(NOT_CONNECTED, undefined, { timeout: 5000 }),
      ).toBeDefined();
      await userEvent
        .setup()
        .click(await screen.findByRole("button", { name: /try again/i }));

      await waitFor(() => expect(backend.sent).toEqual([PROMPT]));
    }, 20_000);

    it("shows the card under each message after a retry that failed the same way, Try Again on the last", async () => {
      const backend = computerNotConnected(savedChat(2));
      renderHost({ sessionResponse: backend.session });

      await waitFor(
        () => expect(screen.getAllByText(NOT_CONNECTED)).toHaveLength(2),
        { timeout: 5000 },
      );
      expect(screen.getAllByText(PROMPT, { selector: "p" })).toHaveLength(2);
      expect(
        screen.getAllByRole("button", { name: /try again/i }),
      ).toHaveLength(1);
    }, 20_000);
  },
);

// The AI SDK path draws a failed send's card only from the saved chat; the
// runtime draws it from the stream.
describe("a Local PC chat whose computer isn't connected, as the refusal streams in", () => {
  beforeEach(() => {
    streamPath.runtime = true;
  });

  it("offers Try Again, and the same card comes back while the computer still isn't connected", async () => {
    const backend = computerNotConnected();
    renderHost({ sessionResponse: backend.session });
    await typeAndSend(PROMPT);

    await userEvent
      .setup()
      .click(
        await screen.findByRole(
          "button",
          { name: /try again/i },
          { timeout: 5000 },
        ),
      );

    await waitFor(() => expect(backend.sent).toEqual([PROMPT, PROMPT]));
    await waitFor(() =>
      expect(screen.getAllByText(NOT_CONNECTED)).toHaveLength(2),
    );
    expect(screen.getAllByRole("button", { name: /try again/i })).toHaveLength(
      1,
    );
    // Each card shown live is the row the backend saved, so the check at the
    // end of each turn finds nothing to report.
    await waitFor(() => expect(turnsNotYetCheckedAgainstTheChat()).toBe(0), {
      timeout: 10_000,
    });
    expect(driftReports()).toEqual([]);
  }, 20_000);
});

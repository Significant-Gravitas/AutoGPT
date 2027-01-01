import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import {
  assistantTextChunks,
  createStreamHold,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { act, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { UIMessageChunk } from "ai";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clickStop,
  renderHost,
  resetChatRuntimes,
  sessionDetail,
  STREAM_PATHS,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  typeAndSend,
} from "./sse-helpers";
import { useCopilotUIStore } from "../store";

// Stop discards the follow-ups queued before it on the server, and their text
// goes back to the composer of the chat that was stopped.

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

// The sign-in token a request waits for before it leaves.
const token = vi.hoisted(() => ({ ready: Promise.resolve() }));

vi.mock("../helpers", async (importActual) => {
  const actual = await importActual<typeof import("../helpers")>();
  return {
    ...actual,
    getCopilotAuthHeaders: async () => {
      await token.ready;
      return { "x-test-auth": "yes" };
    },
  };
});

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isUserLoading: false, isLoggedIn: true }),
}));

const streamPath = vi.hoisted(() => ({ runtime: false }));

vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) =>
      flag === actual.Flag.COPILOT_STREAM_RUNTIME ? streamPath.runtime : false,
  };
});

const toast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return { ...actual, toast };
});

const FIRST = "Plan my week";
const QUEUED = "Also check Friday";
const SECOND_QUEUED = "And Saturday";
const LIVE_PARTIAL = "Looking at your calendar";
const SESSION_URL = `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}`;
// The generated client reaches these through the app's proxy.
const PROXIED_SESSION_URL = `*/api/chat/sessions/${TEST_SESSION_ID}`;

beforeEach(() => {
  resetChatRuntimes();
  toast.mockClear();
  sessionStorage.clear();
  // Composer drafts are kept per signed-in user and chat.
  useAuthStore.setState({
    user: {
      id: "test-user",
      email: "test-user@example.com",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
});

afterEach(() => {
  // A failed assertion would otherwise leave a held request pending.
  for (const release of heldGates.splice(0)) release();
  token.ready = Promise.resolve();
  useCopilotUIStore.setState({ copilotLlmModel: "standard" });
  vi.useRealTimers();
  resetChatRuntimes();
  server.resetHandlers();
});

describe.each(STREAM_PATHS)("on the %s path", (path) => {
  beforeEach(() => {
    streamPath.runtime = path === "stream runtime";
  });

  // The page re-reads the buffer the moment it stops, while the cancel is
  // still clearing it; either answer must leave the strip empty.
  it.each(["before", "after"])(
    "Stop puts a follow-up queued before it back in the composer (re-read answered %s the cancel)",
    async (order) => {
      const { buffer } = await queueAFollowUpWhileOttoAnswers();
      const cancel = hold();
      buffer.cancelGate = cancel.until;
      const reread = hold();
      if (order === "after") buffer.peekGate = reread.until;
      const askedBeforeStop = buffer.peeksAsked;

      await clickStop();
      await waitFor(() =>
        expect(buffer.peeksAsked).toBeGreaterThan(askedBeforeStop),
      );
      if (order === "before") {
        await waitFor(() =>
          expect(buffer.newestPeekAnswered).toBeGreaterThan(askedBeforeStop),
        );
        cancel.release();
      } else {
        cancel.release();
        await waitFor(() => expect(buffer.cancelsAnswered).toBe(1));
        reread.release();
      }

      await waitFor(() => expect(composer().value).toBe(QUEUED), {
        timeout: 5000,
      });
      await waitFor(
        () =>
          expect(buffer.newestPeekAnswered).toBeGreaterThan(askedBeforeStop),
        { timeout: 5000 },
      );
      expect(buffer.messages).toEqual([]);
      expect(screen.queryByText("Queued")).toBeNull();
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Queued message not sent" }),
      );
    },
    20_000,
  );

  // The Stop goes through the app's proxy and the message straight to the
  // backend, where it could arrive first and be discarded (SECRT-4304).
  it.each(["answered", "failed"])(
    "a message sent right after Stop shows at once and leaves once the Stop is %s",
    async (outcome) => {
      holdTheClock();
      const { buffer } = await ottoAnswers();
      const cancel = hold();
      buffer.cancelGate = cancel.until;
      buffer.cancelFails = outcome === "failed";
      const sent = answerEachMessage(buffer);

      await clickStop();
      await typeAndSend("Just Monday");
      await screen.findByText("Just Monday");
      expect(sent).toEqual([]);

      cancel.release();
      await screen.findByText("Answer to Just Monday", undefined, {
        timeout: 5000,
      });
      expect(sent).toEqual(["Just Monday, after 1 Stop"]);
    },
    20_000,
  );

  // A send also waits there until the page knows what the plan allows.
  it("a message sent right after Stop waits for it on a page just opened", async () => {
    holdTheClock();
    useCopilotUIStore.setState({ copilotLlmModel: "advanced" });
    const offers = hold();
    server.use(
      http.get("*/api/chat/connections", async () => {
        await offers.until;
        return HttpResponse.json({ offers: [] });
      }),
    );
    const { buffer, host } = await ottoAnswersAsThePageOpens();
    const cancel = hold();
    buffer.cancelGate = cancel.until;
    const sent = answerEachMessage(buffer);

    await clickStop();
    await typeAndSend("Just Monday");
    offers.release();
    await screen.findByRole("button", { name: "Sending" });
    expect(screen.getByText("Just Monday")).toBeDefined();
    expect(sent).toEqual([]);

    cancel.release();
    await screen.findByText("Answer to Just Monday", undefined, {
      timeout: 5000,
    });
    expect(sent).toEqual(["Just Monday, after 1 Stop"]);
    // A page still open would read the reset runtime's turn again.
    host.unmount();
  }, 20_000);

  it("a second message waits behind the one still held", async () => {
    holdTheClock();
    const { buffer } = await ottoAnswers();
    const cancel = hold();
    buffer.cancelGate = cancel.until;
    const sent = answerEachMessage(buffer);

    await clickStop();
    await typeAndSend("Just Monday");
    await screen.findByText("Just Monday");
    await sendFollowUp("And Tuesday");
    expect(buffer.messages).toEqual([]);

    cancel.release();
    await waitFor(() => expect(buffer.messages).toEqual(["And Tuesday"]), {
      timeout: 5000,
    });
    expect(sent).toEqual(["Just Monday, after 1 Stop"]);
  }, 20_000);

  it("a second message waits behind one still getting its token", async () => {
    holdTheClock();
    const { buffer } = await ottoAnswers();
    const cancel = hold();
    buffer.cancelGate = cancel.until;
    const sent = answerEachMessage(buffer);

    await clickStop();
    const firstToken = hold();
    token.ready = firstToken.until;
    await typeAndSend("Just Monday");
    await screen.findByText("Just Monday");
    token.ready = Promise.resolve();
    await sendFollowUp("And Tuesday");
    firstToken.release();
    // Time enough for a request that doesn't wait to arrive.
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect(buffer.messages).toEqual([]);

    cancel.release();
    await waitFor(() => expect(buffer.messages).toEqual(["And Tuesday"]), {
      timeout: 5000,
    });
    expect(sent).toEqual(["Just Monday, after 1 Stop"]);
  }, 20_000);

  // So a Stop never has a held message to deal with.
  it("offers no Stop while a message is held", async () => {
    holdTheClock();
    const { buffer } = await ottoAnswers();
    const cancel = hold();
    buffer.cancelGate = cancel.until;
    answerEachMessage(buffer);

    await clickStop();
    await typeAndSend("Just Monday");

    await screen.findByRole("button", { name: "Sending" });
    expect(screen.queryByRole("button", { name: "Stop" })).toBeNull();

    cancel.release();
    await screen.findByText("Answer to Just Monday", undefined, {
      timeout: 5000,
    });
  }, 20_000);

  it("Stop puts every follow-up queued before it back, under one notice", async () => {
    const { buffer } = await queueAFollowUpWhileOttoAnswers();
    await sendFollowUp(SECOND_QUEUED);
    await waitFor(() =>
      expect(buffer.messages).toEqual([QUEUED, SECOND_QUEUED]),
    );

    await clickStop();

    await waitFor(
      () => expect(composer().value).toBe(`${QUEUED}\n\n${SECOND_QUEUED}`),
      { timeout: 5000 },
    );
    expect(screen.queryByText("Queued")).toBeNull();
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Queued messages not sent",
        description:
          "Stop cancels what Otto hadn't read yet. They're back in the composer of the chat you stopped.",
      }),
    );
  }, 20_000);

  it("Stop gives nothing back when the stopped turn already read the follow-up", async () => {
    const { buffer } = await queueAFollowUpWhileOttoAnswers();
    buffer.messages = [];
    const cancels = buffer.cancelsAnswered;
    // Only the Stop may clear the chip here, not a re-read of the empty buffer.
    const reread = hold();
    buffer.peekGate = reread.until;

    await clickStop();

    await waitFor(() => expect(buffer.cancelsAnswered).toBe(cancels + 1), {
      timeout: 5000,
    });
    await waitFor(() => expect(screen.queryByText("Queued")).toBeNull(), {
      timeout: 5000,
    });
    expect(composer().value).toBe("");
    expect(toast).not.toHaveBeenCalledWith(
      expect.objectContaining({ title: "Queued message not sent" }),
    );
    reread.release();
  }, 20_000);

  it("a Stop that can't tell what it discarded leaves the queued follow-up shown", async () => {
    const { buffer } = await queueAFollowUpWhileOttoAnswers();
    buffer.discardsKnown = false;
    buffer.cancelReason = "cancel_published_not_confirmed";
    const cancel = hold();
    buffer.cancelGate = cancel.until;

    await clickStop();
    // The Stop raises this toast in the same tick as it hands the page what it
    // discarded, and act renders the page's answer to that before it returns.
    await act(async () => {
      cancel.release();
      await vi.waitFor(
        () =>
          expect(toast).toHaveBeenCalledWith(
            expect.objectContaining({ title: "Stop may take a moment" }),
          ),
        { timeout: 5000 },
      );
    });

    expect(screen.getByText("Queued")).toBeDefined();
    expect(composer().value).toBe("");
    expect(toast).not.toHaveBeenCalledWith(
      expect.objectContaining({ title: "Queued message not sent" }),
    );
  }, 20_000);

  it("a follow-up still being sent at the Stop loses its chip once the server discards it", async () => {
    const { buffer } = await ottoAnswers();
    const send = hold();
    buffer.sendGate = send.until;
    await sendFollowUp();
    await waitFor(() => expect(buffer.messages).toEqual([QUEUED]));
    const cancel = hold();
    buffer.cancelGate = cancel.until;
    // The re-read at the Stop answers after the cancel, so it can't clear the chip.
    const reread = hold();
    buffer.peekGate = reread.until;

    await clickStop();
    send.release();
    await screen.findByText("Queued");
    cancel.release();

    await waitFor(() => expect(composer().value).toBe(QUEUED), {
      timeout: 5000,
    });
    expect(screen.queryByText("Queued")).toBeNull();
    reread.release();
  }, 20_000);

  it("a follow-up still being sent at the Stop leaves no chip when the re-read finds it first", async () => {
    // The re-read at the Stop answers before both the send and the cancel.
    const { buffer } = await ottoAnswers();
    const send = hold();
    buffer.sendGate = send.until;
    await sendFollowUp();
    await waitFor(() => expect(buffer.messages).toEqual([QUEUED]));
    const cancel = hold();
    buffer.cancelGate = cancel.until;

    const askedBeforeStop = buffer.peeksAsked;
    await clickStop();
    await waitFor(
      () => expect(buffer.newestPeekAnswered).toBeGreaterThan(askedBeforeStop),
      { timeout: 5000 },
    );
    send.release();
    await screen.findByText("Queued");
    cancel.release();

    await waitFor(() => expect(composer().value).toBe(QUEUED), {
      timeout: 5000,
    });
    expect(buffer.cancelsAnswered).toBe(1);
    expect(screen.queryAllByText("Queued")).toEqual([]);
  }, 20_000);

  it("a follow-up still being sent at the Stop goes back to the composer when the re-read fails", async () => {
    const { buffer } = await ottoAnswers();
    const send = hold();
    buffer.sendGate = send.until;
    await sendFollowUp();
    await waitFor(() => expect(buffer.messages).toEqual([QUEUED]));
    const cancel = hold();
    buffer.cancelGate = cancel.until;
    // The backend is briefly unreachable, so the re-read at the Stop fails.
    buffer.peeksFail = true;
    const rejections = recordUnhandledRejections();
    try {
      await clickStop();
      await waitFor(() => expect(buffer.peeksFailed).toBeGreaterThan(0), {
        timeout: 5000,
      });
      send.release();
      await screen.findByText("Queued");
      cancel.release();

      await waitFor(() => expect(composer().value).toBe(QUEUED), {
        timeout: 5000,
      });
      expect(screen.queryByText("Queued")).toBeNull();
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(rejections.reasons).toEqual([]);
    } finally {
      rejections.stop();
    }
  }, 20_000);

  it("a follow-up given back after a switch to another chat stays with the stopped chat", async () => {
    const { buffer, host } = await queueAFollowUpWhileOttoAnswers();
    const cancel = hold();
    buffer.cancelGate = cancel.until;

    await clickStop();
    host.unmount();
    const other = renderHost({ searchParams: "?sessionId=another-chat" });
    cancel.release();
    await waitFor(() => expect(buffer.cancelsAnswered).toBe(1), {
      timeout: 5000,
    });
    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Queued message not sent" }),
      ),
    );
    expect(composer().value).toBe("");

    other.unmount();
    renderHost();
    await waitFor(() => expect(composer().value).toBe(QUEUED), {
      timeout: 5000,
    });
  }, 20_000);
});

async function queueAFollowUpWhileOttoAnswers() {
  const { buffer, host } = await ottoAnswers();
  await sendFollowUp();
  await screen.findByText("Queued");
  expect(buffer.messages).toEqual([QUEUED]);
  return { buffer, host };
}

async function ottoAnswers() {
  const { hold } = createStreamHold(4);
  server.use(
    http.post(`${SESSION_URL}/stream`, ({ request }) =>
      streamSseResponse(stoppableTurnChunks(), {
        hold,
        abortSignal: request.signal,
      }),
    ),
  );
  const host = renderHost();
  const buffer = serverPendingBuffer();

  await typeAndSend(FIRST);
  await screen.findByText(LIVE_PARTIAL, undefined, { timeout: 5000 });
  return { buffer, host };
}

async function ottoAnswersAsThePageOpens() {
  const { hold } = createStreamHold(4);
  server.use(
    http.get(`${SESSION_URL}/stream`, ({ request }) =>
      streamSseResponse(stoppableTurnChunks(), {
        hold,
        turnId: "turn-1",
        abortSignal: request.signal,
      }),
    ),
  );
  const host = renderHost({
    sessionResponse: http.get(PROXIED_SESSION_URL, () =>
      HttpResponse.json(
        sessionDetail({
          active_stream: buffer.cancelsAnswered
            ? null
            : {
                turn_id: "turn-1",
                last_message_id: "0-0",
                started_at: "2026-05-13T00:04:00Z",
              },
        }),
      ),
    ),
  });
  const buffer = serverPendingBuffer();
  await screen.findByText(LIVE_PARTIAL, undefined, { timeout: 5000 });
  return { buffer, host };
}

/** The page gives up on a Stop after 8 seconds. Only a running test advances
 *  this clock, so a paused runner can't use them up. */
function holdTheClock() {
  vi.useFakeTimers({ shouldAdvanceTime: true });
}

/** Lists each new message with how many Stops had been answered before it. */
function answerEachMessage(buffer: ReturnType<typeof serverPendingBuffer>) {
  const sent: string[] = [];
  server.use(
    http.post(`${SESSION_URL}/stream`, async ({ request }) => {
      const { message } = (await request.json()) as { message: string };
      sent.push(`${message}, after ${buffer.cancelsAnswered} Stop`);
      return streamSseResponse(
        assistantTextChunks(`Answer to ${message}`, {
          messageId: "next-answer",
          textPartId: "next-answer-text",
        }),
        { abortSignal: request.signal },
      );
    }),
  );
  return sent;
}

async function sendFollowUp(text = QUEUED) {
  const user = userEvent.setup();
  await user.type(composer(), text);
  await user.click(screen.getByRole("button", { name: "Queue message" }));
}

// The pending buffer as the server holds it; the cancel reports what it
// discarded. A test holds a gate to set the order the re-read, the send and
// the cancel answer in.
function serverPendingBuffer() {
  const buffer = {
    messages: [] as string[],
    peeksAsked: 0,
    // Which re-read, counting from the first asked, answered most recently.
    newestPeekAnswered: 0,
    cancelsAnswered: 0,
    // False when the cancel's own step failed and it can't say what it took.
    discardsKnown: true,
    cancelReason: null as string | null,
    cancelFails: false,
    // True while the backend is unreachable: a re-read gets the proxy's 502.
    peeksFail: false,
    peeksFailed: 0,
    // A re-read reads the buffer when asked and answers once this resolves.
    peekGate: Promise.resolve(),
    // The cancel also answers only after the send.
    sendGate: Promise.resolve(),
    cancelGate: Promise.resolve(),
  };
  server.use(
    http.post(`${SESSION_URL}/messages/pending`, async ({ request }) => {
      const { message } = (await request.json()) as { message: string };
      buffer.messages = [...buffer.messages, message];
      await buffer.sendGate;
      return HttpResponse.json({
        buffer_length: buffer.messages.length,
        max_buffer_length: 10,
        turn_in_flight: true,
      });
    }),
    http.get(`${PROXIED_SESSION_URL}/messages/pending`, async () => {
      if (buffer.peeksFail) {
        buffer.peeksFailed += 1;
        return HttpResponse.json({ detail: "fetch failed" }, { status: 502 });
      }
      buffer.peeksAsked += 1;
      const asked = buffer.peeksAsked;
      const messages = buffer.messages;
      await buffer.peekGate;
      buffer.newestPeekAnswered = Math.max(buffer.newestPeekAnswered, asked);
      return HttpResponse.json({ count: messages.length, messages });
    }),
    http.post(`${PROXIED_SESSION_URL}/cancel`, async () => {
      await buffer.sendGate;
      await buffer.cancelGate;
      const discarded = buffer.messages;
      buffer.messages = [];
      buffer.cancelsAnswered += 1;
      if (buffer.cancelFails) return HttpResponse.json({}, { status: 502 });
      return HttpResponse.json({
        cancelled: true,
        reason: buffer.cancelReason,
        discarded_messages: buffer.discardsKnown ? discarded : null,
      });
    }),
  );
  return buffer;
}

function recordUnhandledRejections() {
  const reasons: unknown[] = [];
  const record = (reason: unknown) => reasons.push(reason);
  process.on("unhandledRejection", record);
  return { reasons, stop: () => process.off("unhandledRejection", record) };
}

const heldGates: Array<() => void> = [];

function hold() {
  let release = () => {};
  const until = new Promise<void>((resolve) => {
    release = resolve;
  });
  heldGates.push(release);
  return { until, release };
}

function composer() {
  return screen.getByLabelText(/chat message input/i) as HTMLTextAreaElement;
}

// Held open after the first delta, so only the Stop click ends it.
function stoppableTurnChunks(): UIMessageChunk[] {
  return [
    { type: "start", messageId: "stopped-turn" },
    { type: "start-step" },
    { type: "text-start", id: "stopped-text" },
    // The trailing space lets the smoother release the last word.
    { type: "text-delta", id: "stopped-text", delta: `${LIVE_PARTIAL} ` },
    { type: "text-end", id: "stopped-text" },
    { type: "finish-step" },
    { type: "finish" },
  ];
}

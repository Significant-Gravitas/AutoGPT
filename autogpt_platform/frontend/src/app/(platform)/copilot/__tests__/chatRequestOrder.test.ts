import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  heldMessageIsTaken,
  holdBehindStops,
  sendStop,
} from "../chatRequestOrder";

// A chat of its own for each test: what a chat waits for outlives a test.
let chat = "";
// What reached the server, in order.
let received: string[] = [];
let pageIsHidden = false;
let replyStatus = 200;
// The server answers a message once this resolves.
let replyIsReady = Promise.resolve();

beforeEach(() => {
  vi.useFakeTimers();
  chat = crypto.randomUUID();
  received = [];
  pageIsHidden = false;
  replyStatus = 200;
  replyIsReady = Promise.resolve();
  vi.spyOn(document, "visibilityState", "get").mockImplementation(() =>
    pageIsHidden ? "hidden" : "visible",
  );
});

afterEach(async () => {
  // Whatever a failed test left unanswered is given up on.
  await vi.runAllTimersAsync();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("a chat's requests", () => {
  it("hold a message until the Stop before it is answered", async () => {
    const stop = pressStop();
    const answered = sendMessage("correction");
    await vi.advanceTimersByTimeAsync(5_000);
    expect(received).toEqual(["stop"]);

    stop.answer();
    await answered;

    expect(received).toEqual(["stop", "correction"]);
  });

  it("send the message when the Stop fails", async () => {
    const stop = pressStop();
    const answered = sendMessage("correction");
    stop.fail();
    await answered;

    expect(received).toEqual(["stop", "correction"]);
  });

  it("send the message after 8 seconds when the Stop hangs", async () => {
    const stop = pressStop();
    void sendMessage("correction");
    await vi.advanceTimersByTimeAsync(7_999);
    expect(received).toEqual(["stop"]);
    await vi.advanceTimersByTimeAsync(1);

    expect(received).toEqual(["stop", "correction"]);
    stop.answer();
  });

  it.each(["before", "while"])(
    "send the message at once when the page is hidden %s it is held",
    async (when) => {
      const stop = pressStop();
      if (when === "before") pageIsHidden = true;
      void sendMessage("correction");
      if (when === "while") {
        pageIsHidden = true;
        document.dispatchEvent(new Event("visibilitychange"));
      }
      await flush();

      expect(received).toEqual(["stop", "correction"]);
      stop.answer();
    },
  );

  it("wait for every Stop sent before the message", async () => {
    const first = pressStop();
    const second = pressStop();
    void sendMessage("correction");
    first.answer();
    await flush();
    expect(received).toEqual(["stop", "stop"]);

    second.answer();
    await flush();
    expect(received).toEqual(["stop", "stop", "correction"]);
  });

  it("send a second Stop at once", async () => {
    const first = pressStop();
    void sendMessage("correction");
    const second = pressStop();
    expect(received).toEqual(["stop", "stop"]);

    first.answer();
    second.answer();
  });

  it.each([
    [200, true],
    [429, false],
  ])(
    "tell a follow-up whether a %i took its message",
    async (status, taken) => {
      const stop = pressStop();
      replyStatus = status;
      void sendMessage("correction");
      const followUp = heldMessageIsTaken(chat);
      stop.answer();

      expect(await followUp).toBe(taken);
      expect(await heldMessageIsTaken(chat)).toBe(true);
    },
  );

  it("hold a follow-up while the message ahead of it is on its way", async () => {
    const stop = pressStop();
    let isTaken: boolean | undefined;
    void heldMessageIsTaken(chat).then((taken) => (isTaken = taken));
    await flush();
    replyStatus = 429;
    void sendMessage("correction");
    await flush();
    expect(isTaken).toBeUndefined();

    stop.answer();
    await flush();
    expect(isTaken).toBe(false);
  });

  it("hold a follow-up no longer than the message ahead of it", async () => {
    const stop = pressStop();
    void sendMessage("correction");
    await vi.advanceTimersByTimeAsync(6_000);
    let isTaken: boolean | undefined;
    void heldMessageIsTaken(chat).then((taken) => (isTaken = taken));
    await vi.advanceTimersByTimeAsync(1_999);
    expect(isTaken).toBeUndefined();

    await vi.advanceTimersByTimeAsync(1);
    expect(received).toEqual(["stop", "correction"]);
    expect(isTaken).toBe(true);
    stop.answer();
  });

  it("tell a follow-up of a refusal that comes while the Stop hangs", async () => {
    const stop = pressStop();
    let answer = () => {};
    replyIsReady = new Promise((resolve) => (answer = resolve));
    replyStatus = 429;
    void sendMessage("correction");
    pageIsHidden = true;
    document.dispatchEvent(new Event("visibilitychange"));
    pageIsHidden = false;
    await flush();
    expect(received).toEqual(["stop", "correction"]);

    const isTaken = heldMessageIsTaken(chat);
    answer();
    await flush();
    stop.answer();

    expect(await isTaken).toBe(false);
  });

  it("wait for a Stop that hangs only once", async () => {
    const stop = pressStop();
    void sendMessage("correction");
    await vi.advanceTimersByTimeAsync(8_000);
    await sendMessage("later");

    expect(received).toEqual(["stop", "correction", "later"]);
    stop.answer();
  });

  it("leave other chats, reads and later messages alone", async () => {
    const stop = pressStop();
    await sendMessage("elsewhere", "another chat");
    await holdBehindStops(chat, server)("/stream", { method: "GET" });
    expect(received).toEqual(["stop", "elsewhere", "GET"]);

    stop.answer();
    await flush();
    await sendMessage("later");
    expect(received).toEqual(["stop", "elsewhere", "GET", "later"]);
  });
});

async function server(_input: RequestInfo | URL, init?: RequestInit) {
  received.push(
    typeof init?.body === "string" ? JSON.parse(init.body).message : "GET",
  );
  await replyIsReady;
  return new Response("reply", { status: replyStatus });
}

function sendMessage(message: string, sessionId = chat) {
  return holdBehindStops(sessionId, server)("/stream", {
    method: "POST",
    body: JSON.stringify({ message, file_ids: null }),
  });
}

function pressStop() {
  let answer = () => {};
  let fail = () => {};
  const answered = sendStop(chat, () => {
    received.push("stop");
    return new Promise<void>((resolve, reject) => {
      answer = resolve;
      fail = () => reject(new Error("proxy down"));
    });
  });
  answered.catch(() => undefined);
  return { answer, fail };
}

async function flush() {
  await vi.advanceTimersByTimeAsync(0);
}

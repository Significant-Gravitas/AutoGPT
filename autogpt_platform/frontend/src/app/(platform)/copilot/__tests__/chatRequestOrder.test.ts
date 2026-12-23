import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  heldMessageIsTaken,
  holdBehindStops,
  sendStop,
} from "../chatRequestOrder";

const CHAT = "chat";

// What reached the server, in order.
let received: string[] = [];
let pageIsHidden = false;
let replyStatus = 200;

beforeEach(() => {
  vi.useFakeTimers();
  received = [];
  pageIsHidden = false;
  replyStatus = 200;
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

  it("send the message at once when the page is hidden", async () => {
    const stop = pressStop();
    void sendMessage("correction");
    pageIsHidden = true;
    document.dispatchEvent(new Event("visibilitychange"));
    await flush();

    expect(received).toEqual(["stop", "correction"]);
    stop.answer();
  });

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
      const followUp = heldMessageIsTaken(CHAT);
      stop.answer();

      expect(await followUp).toBe(taken);
      expect(await heldMessageIsTaken(CHAT)).toBe(true);
    },
  );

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
    await holdBehindStops(CHAT, server)("/stream", { method: "GET" });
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
  return new Response("reply", { status: replyStatus });
}

function sendMessage(message: string, chat = CHAT) {
  return holdBehindStops(chat, server)("/stream", {
    method: "POST",
    body: JSON.stringify({ message, file_ids: null }),
  });
}

function pressStop() {
  let answer = () => {};
  let fail = () => {};
  const answered = sendStop(CHAT, () => {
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

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  afterHeldMessages,
  sendMessagesInOrder,
  sendStopInOrder,
} from "../chatRequestOrder";

const CHAT = "chat";

// What reached the server, in order.
let received: string[] = [];
let pageIsHidden = false;

beforeEach(() => {
  vi.useFakeTimers();
  received = [];
  pageIsHidden = false;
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

  it("wait for every Stop sent before the message, and none after it", async () => {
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

  it("send a held message before the Stop pressed after it", async () => {
    const first = pressStop();
    const reader = new AbortController();
    const reading = sendMessage("correction", reader.signal);
    reader.abort();
    const second = pressStop();
    await expect(reading).rejects.toMatchObject({ name: "AbortError" });
    expect(received).toEqual(["stop"]);

    first.answer();
    await flush();

    expect(received).toEqual(["stop", "correction", "stop"]);
    second.answer();
  });

  it("hold a follow-up until the held message is taken", async () => {
    const stop = pressStop();
    void sendMessage("correction");
    const followUp = afterHeldMessages(CHAT).then(() =>
      received.push("follow-up"),
    );
    stop.answer();
    await followUp;

    expect(received).toEqual(["stop", "correction", "follow-up"]);
  });

  it("leave other chats, reads and later messages alone", async () => {
    const stop = pressStop();
    await sendMessage("elsewhere", undefined, "another chat");
    await sendMessagesInOrder(CHAT, server)("/stream", { method: "GET" });
    expect(received).toEqual(["stop", "elsewhere", "GET"]);

    stop.answer();
    await flush();
    await sendMessage("later");
    expect(received).toEqual(["stop", "elsewhere", "GET", "later"]);
  });
});

async function server(_input: RequestInfo | URL, init?: RequestInit) {
  init?.signal?.throwIfAborted();
  received.push(typeof init?.body === "string" ? init.body : "GET");
  return new Response("reply");
}

function sendMessage(body: string, signal?: AbortSignal, chat = CHAT) {
  return sendMessagesInOrder(chat, server)("/stream", {
    method: "POST",
    body,
    signal,
  });
}

function pressStop() {
  let answer = () => {};
  let fail = () => {};
  const answered = sendStopInOrder(CHAT, () => {
    received.push("stop");
    return new Promise<void>((resolve, reject) => {
      answer = resolve;
      fail = () => reject(new Error("proxy down"));
    });
  });
  answered.catch(() => undefined);
  // Read when called: a Stop behind a held message is sent later.
  return { answer: () => answer(), fail: () => fail() };
}

async function flush() {
  await vi.advanceTimersByTimeAsync(0);
}

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { takeUnansweredStop, whileStopUnanswered } from "../unansweredStops";

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("takeUnansweredStop", () => {
  it("is for the first message after a Stop, in that chat only", async () => {
    const stop = sendStop("chat");

    expect(takeUnansweredStop("another chat")).toBe(false);
    expect(takeUnansweredStop("chat")).toBe(true);
    expect(takeUnansweredStop("chat")).toBe(false);

    await stop.answer();
  });

  it("ends with the Stop's answer", async () => {
    const stop = sendStop("chat");
    await stop.answer();

    expect(takeUnansweredStop("chat")).toBe(false);
  });

  it("ends when the Stop's request fails", async () => {
    const stop = sendStop("chat");
    await stop.fail();

    expect(takeUnansweredStop("chat")).toBe(false);
  });

  it("keeps a second Stop when the first is answered", async () => {
    const first = sendStop("chat");
    expect(takeUnansweredStop("chat")).toBe(true);
    const second = sendStop("chat");
    await first.answer();

    expect(takeUnansweredStop("chat")).toBe(true);
    expect(takeUnansweredStop("chat")).toBe(false);

    await second.answer();
  });

  it("covers every Stop sent before the message", async () => {
    const stops = [sendStop("chat"), sendStop("chat")];

    expect(takeUnansweredStop("chat")).toBe(true);
    expect(takeUnansweredStop("chat")).toBe(false);

    for (const stop of stops) await stop.answer();
  });

  it("stops counting a Stop that hangs", async () => {
    const stop = sendStop("chat");
    vi.advanceTimersByTime(10_000);

    expect(takeUnansweredStop("chat")).toBe(false);

    await stop.answer();
  });
});

function sendStop(sessionId: string) {
  let resolve = () => {};
  let reject = (_: Error) => {};
  const answered = whileStopUnanswered(
    sessionId,
    () =>
      new Promise<void>((onAnswer, onFailure) => {
        resolve = onAnswer;
        reject = onFailure;
      }),
  );
  return {
    async answer() {
      resolve();
      await answered;
    },
    async fail() {
      reject(new Error("proxy down"));
      await expect(answered).rejects.toThrow("proxy down");
    },
  };
}

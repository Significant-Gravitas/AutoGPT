import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  STOPPED_TURN_FOCUS_READS,
  STOPPED_TURN_RETRY_MS,
  StoppedTurnRecovery,
} from "../helpers";

vi.mock("@/lib/auth/actions", () => ({
  getWebSocketToken: vi.fn(),
}));

const SESSION = "session-1";

/** A chat whose session reads land when the test says. A read covers a
 *  save notice only when it started after the notice. */
function fakeChat() {
  let clock = 0;
  let covered = 0;
  const chat = {
    sessionId: SESSION,
    rereadIfIdle: vi.fn(),
    trackSessionRead() {
      const before = clock;
      return () => covered > before;
    },
    /** Starts a read; the returned function lands it. */
    startRead() {
      const started = ++clock;
      return () => {
        covered = Math.max(covered, started);
      };
    },
    read() {
      chat.startRead()();
    },
  };
  return chat;
}

function stopped(turnId?: string, turnSaved = false) {
  return {
    type: "copilot_completion",
    event: "session_completed",
    session_id: SESSION,
    status: "failed",
    cancelled: true,
    turn_saved: turnSaved,
    ...(turnId === undefined ? {} : { turn_id: turnId }),
  };
}

function saved(turnId: string, sessionId = SESSION) {
  return {
    type: "copilot_refresh",
    event: "stopped_turn_saved",
    session_id: sessionId,
    turn_id: turnId,
  };
}

function focus() {
  window.dispatchEvent(new Event("focus"));
}

let chat: ReturnType<typeof fakeChat>;
let recovery: StoppedTurnRecovery;

beforeEach(() => {
  vi.useFakeTimers();
  chat = fakeChat();
  recovery = new StoppedTurnRecovery(chat);
});

afterEach(() => {
  recovery.dispose();
  vi.useRealTimers();
});

describe("StoppedTurnRecovery", () => {
  it("ignores a notice for another chat", () => {
    recovery.onNotification(saved("turn", "another-session"));
    expect(chat.rereadIfIdle).not.toHaveBeenCalled();
    expect(recovery.active).toBe(false);
  });

  it("ends after one read when the completion says the save landed", () => {
    recovery.onNotification(stopped("turn", true));
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(1);
    chat.read();
    vi.advanceTimersByTime(STOPPED_TURN_RETRY_MS[0]);
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(1);
    expect(recovery.active).toBe(false);
  });

  it("reads again on the save notice and ends once a read covers it", () => {
    recovery.onNotification(stopped("turn"));
    recovery.onNotification(saved("turn"));
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(2);
    chat.read();
    focus();
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(2);
    expect(recovery.active).toBe(false);
  });

  it("accepts a save notice that arrives before its completion", () => {
    recovery.onNotification(saved("turn"));
    recovery.onNotification(stopped("turn"));
    // Both reads failed: the timed read tries again.
    vi.advanceTimersByTime(STOPPED_TURN_RETRY_MS[0]);
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(3);
    chat.read();
    vi.advanceTimersByTime(STOPPED_TURN_RETRY_MS[1]);
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(3);
    expect(recovery.active).toBe(false);
  });

  it("does not let a read already in flight cover the save notice", () => {
    recovery.onNotification(stopped("turn"));
    const landStaleRead = chat.startRead();
    recovery.onNotification(saved("turn"));
    landStaleRead();
    focus();
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(3);
    expect(recovery.active).toBe(true);
    chat.read();
    vi.advanceTimersByTime(STOPPED_TURN_RETRY_MS[0]);
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(3);
    expect(recovery.active).toBe(false);
  });

  it("keeps a newer stopped turn pending after an older turn's late completion and save", () => {
    recovery.onNotification(stopped("new"));
    recovery.onNotification(stopped("old"));
    recovery.onNotification(saved("old"));
    chat.read();
    chat.rereadIfIdle.mockClear();
    vi.advanceTimersByTime(STOPPED_TURN_RETRY_MS[0]);
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(1);
    expect(recovery.active).toBe(true);

    recovery.onNotification(saved("new"));
    chat.read();
    chat.rereadIfIdle.mockClear();
    vi.advanceTimersByTime(STOPPED_TURN_RETRY_MS[0]);
    expect(chat.rereadIfIdle).not.toHaveBeenCalled();
    expect(recovery.active).toBe(false);
  });

  it("rereads on focus while the timed reads run", () => {
    recovery.onNotification(stopped("turn"));
    focus();
    focus();
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(3);
    expect(recovery.active).toBe(true);
  });

  it("stops after the timed reads and a few focus reads when no save notice comes", () => {
    recovery.onNotification(stopped("turn"));
    for (const delay of STOPPED_TURN_RETRY_MS) vi.advanceTimersByTime(delay);
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(
      1 + STOPPED_TURN_RETRY_MS.length,
    );
    chat.rereadIfIdle.mockClear();
    // An outage that outlasts the timed reads: focus still recovers, a few
    // times, then the chat stops reading on every focus.
    for (let i = 0; i < STOPPED_TURN_FOCUS_READS + 2; i++) focus();
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(STOPPED_TURN_FOCUS_READS);
    expect(recovery.active).toBe(false);
  });

  it("starts a fresh schedule for a save notice after the last one ran out", () => {
    recovery.onNotification(stopped("first"));
    for (const delay of STOPPED_TURN_RETRY_MS) vi.advanceTimersByTime(delay);
    recovery.onNotification(saved("later"));
    chat.rereadIfIdle.mockClear();
    vi.advanceTimersByTime(STOPPED_TURN_RETRY_MS[0]);
    // The first turn never confirmed its save, so its reads go on.
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(1);
    expect(recovery.active).toBe(true);
  });

  it("only ends recovery for a turn without an id by running out", () => {
    recovery.onNotification(stopped());
    recovery.onNotification(saved("other"));
    chat.read();
    chat.rereadIfIdle.mockClear();
    vi.advanceTimersByTime(STOPPED_TURN_RETRY_MS[0]);
    expect(chat.rereadIfIdle).toHaveBeenCalledTimes(1);
    expect(recovery.active).toBe(true);
  });

  it("drops its timers and focus listener on dispose", () => {
    recovery.onNotification(stopped("turn"));
    recovery.dispose();
    chat.rereadIfIdle.mockClear();
    vi.advanceTimersByTime(STOPPED_TURN_RETRY_MS[0]);
    focus();
    expect(chat.rereadIfIdle).not.toHaveBeenCalled();
    expect(recovery.active).toBe(false);
  });
});

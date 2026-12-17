import { afterEach, describe, expect, test, vi } from "vitest";
import { taskCardId } from "../helpers";
import { refocusCard } from "../jumpTargets";

// After a task action, focus moves to the task's card once the control
// that had it has gone. The search is retried for a while, and must stop
// quietly if the page goes in the meantime (a closed tab, a finished test).

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
  document.body.innerHTML = "";
});

describe("refocusCard", () => {
  test("puts focus on the card once it is drawn", () => {
    vi.useFakeTimers();
    refocusCard("t1");
    const card = document.createElement("section");
    card.id = taskCardId("t1");
    document.body.append(card);

    vi.advanceTimersByTime(100);

    expect(document.activeElement).toBe(card);
  });

  test("stops looking once the page is gone", () => {
    vi.useFakeTimers();
    refocusCard("t-gone");
    vi.stubGlobal("document", undefined);

    expect(() => vi.advanceTimersByTime(5_000)).not.toThrow();
  });
});

import { afterEach, describe, expect, it, onTestFinished } from "vitest";
import {
  forgetHeldFollowUp,
  rememberHeldFollowUp,
  takeHeldFollowUps,
} from "../heldFollowUps";

afterEach(() => {
  window.sessionStorage.clear();
});

/** Reads and removals work, and writes fail until the returned call. */
function fillStorage() {
  const real = window.sessionStorage;
  const full = {
    getItem: (key: string) => real.getItem(key),
    removeItem: (key: string) => real.removeItem(key),
    clear: () => real.clear(),
    setItem: () => {
      throw new DOMException("full", "QuotaExceededError");
    },
  };
  function install(value: unknown) {
    Object.defineProperty(window, "sessionStorage", {
      value,
      configurable: true,
    });
  }
  install(full);
  onTestFinished(() => install(real));
  return () => install(real);
}

describe("heldFollowUps", () => {
  it("hands back what was remembered for a chat, once", () => {
    rememberHeldFollowUp("s1", "first");
    rememberHeldFollowUp("s1", "second");
    rememberHeldFollowUp("s2", "elsewhere");

    expect(takeHeldFollowUps("s1")).toEqual(["first", "second"]);
    expect(takeHeldFollowUps("s1")).toEqual([]);
    expect(takeHeldFollowUps("s2")).toEqual(["elsewhere"]);
  });

  it("forgets only the one copy that went out", () => {
    rememberHeldFollowUp("s1", "same");
    rememberHeldFollowUp("s1", "same");
    forgetHeldFollowUp("s1", "same");
    expect(takeHeldFollowUps("s1")).toEqual(["same"]);
  });

  it("drops the key once nothing is held", () => {
    rememberHeldFollowUp("s1", "only");
    forgetHeldFollowUp("s1", "only");
    expect(window.sessionStorage.length).toBe(0);
  });

  it("keeps them for as long as the page lives when storage refuses", () => {
    const real = window.sessionStorage;
    const full = {
      getItem: () => null,
      setItem: () => {
        throw new DOMException("full", "QuotaExceededError");
      },
      removeItem: () => {
        throw new DOMException("blocked", "SecurityError");
      },
    };
    Object.defineProperty(window, "sessionStorage", {
      value: full,
      configurable: true,
    });
    try {
      rememberHeldFollowUp("s1", "first");
      rememberHeldFollowUp("s1", "second");
      forgetHeldFollowUp("s1", "first");
      expect(takeHeldFollowUps("s1")).toEqual(["second"]);
      expect(takeHeldFollowUps("s1")).toEqual([]);
    } finally {
      Object.defineProperty(window, "sessionStorage", {
        value: real,
        configurable: true,
      });
    }
  });

  it("leaves nothing for a reload to bring back of one that went out", () => {
    rememberHeldFollowUp("s1", "first");
    rememberHeldFollowUp("s1", "second");
    fillStorage();
    forgetHeldFollowUp("s1", "first");

    expect(
      window.sessionStorage.getItem("copilot-held-follow-ups:s1"),
    ).toBeNull();
    expect(takeHeldFollowUps("s1")).toEqual(["second"]);
  });

  it("keeps an earlier one when storage fails for a while", () => {
    rememberHeldFollowUp("s1", "first");
    const empty = fillStorage();
    rememberHeldFollowUp("s1", "second");
    empty();

    expect(takeHeldFollowUps("s1")).toEqual(["first", "second"]);
    expect(takeHeldFollowUps("s1")).toEqual([]);
  });

  it("ignores a corrupt entry instead of throwing", () => {
    window.sessionStorage.setItem("copilot-held-follow-ups:s1", "{not json");
    expect(takeHeldFollowUps("s1")).toEqual([]);
    window.sessionStorage.setItem(
      "copilot-held-follow-ups:s1",
      JSON.stringify([1, "text", null]),
    );
    expect(takeHeldFollowUps("s1")).toEqual(["text"]);
  });
});

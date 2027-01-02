import { describe, expect, it } from "vitest";
import {
  hasSoulClash,
  isSoulWaiting,
  nextSoul,
  type SoulEvent,
  type SoulState,
  soulToShow,
  UNKNOWN_SOUL,
} from "./kept-souls";

const OLD = {
  name: "Maria",
  identity: "You help.",
  voice_preferences: "A",
  boundaries: "Ask.",
};

/** One after the other, each at its own time, on the voice unless it says
 *  otherwise:
 *  "type B" · "read C" (somebody else saved it) · "read fails" · "late read C"
 *  (a page's older copy) · "send" · "saved" and "refused" (the oldest save on
 *  its way; "saved 2" the second) · "open" · "close" · "cancel" ·
 *  "read boundaries No." */
function run(story: string[]) {
  let state: SoulState = nextSoul(UNKNOWN_SOUL, {
    type: "read",
    soul: OLD,
    at: 1,
  });
  state = nextSoul(state, { type: "opened" });
  let server = OLD;
  story.forEach((step, index) => {
    const at = index + 2;
    const [what, ...rest] = step.split(" ");
    const said = rest.join(" ");
    const tell = (event: SoulEvent) => {
      state = nextSoul(state, event);
    };
    if (what === "type") {
      tell({ type: "typed", field: "voice_preferences", text: said });
    } else if (step.startsWith("read boundaries ")) {
      server = { ...server, boundaries: said.replace("boundaries ", "") };
      tell({ type: "read", soul: server, at });
    } else if (what === "read" && said !== "fails") {
      server = { ...server, voice_preferences: said };
      tell({ type: "read", soul: server, at });
    } else if (what === "late") {
      const soul = { ...OLD, voice_preferences: said.replace("read ", "") };
      tell({ type: "read", soul, at: 0 });
    } else if (what === "send") {
      tell({
        type: "sent",
        saveID: index,
        soul: soulToShow(state) ?? OLD,
      });
    } else if (what === "saved") {
      const { saveID, soul: sent } = state.sent[said ? Number(said) - 1 : 0];
      // As the server does.
      server = { ...sent, voice_preferences: sent.voice_preferences.trim() };
      tell({ type: "saved", saveID, soul: server, at });
    } else if (what === "refused") {
      tell({ type: "refused", saveID: state.sent[0].saveID });
    } else if (what === "open") {
      tell({ type: "opened" });
    } else if (what === "close") {
      tell({ type: "closed" });
    } else if (what === "cancel") {
      tell({ type: "cancelled" });
    }
  });
  return {
    shows: soulToShow(state)?.voice_preferences,
    boundaries: soulToShow(state)?.boundaries,
    waits: isSoulWaiting(state),
    clashes: hasSoulClash(state),
  };
}

// The first save's text stands there again when both are on their way.
const TWO_SAVES = ["type B", "send", "type D", "send", "type B"];

describe("a Soul's text, in the order things happen", () => {
  it.each<[string, string[], string, { waits?: true; clashes?: true }]>([
    ["nothing typed: it follows the server", ["read C"], "C", {}],
    ["typed: it waits", ["type B", "close"], "B", { waits: true }],
    ["typed back: nothing waits", ["type B", "type A"], "A", {}],
    ["cancelled", ["type B", "cancel"], "A", {}],
    ["saved", ["type B", "send", "saved"], "B", {}],
    ["refused", ["type B", "send", "refused"], "B", { waits: true }],

    // Somebody else.
    [
      "somebody else saved the same field",
      ["type B", "read C"],
      "B",
      { waits: true, clashes: true },
    ],
    ["somebody else saved the same text", ["type B", "read B"], "B", {}],
    [
      "and the person saves over it",
      ["type B", "read C", "send", "saved"],
      "B",
      {},
    ],
    [
      "somebody else brings back what was there before the person's save",
      ["type B", "send", "type D", "saved", "read A"],
      "D",
      { waits: true, clashes: true },
    ],

    // 1. A failed read says nothing, and a page's older copy neither.
    ["a failed read after a good one", ["read C", "read fails"], "C", {}],
    ["an older copy after a good read", ["read C", "late read A"], "C", {}],
    [
      "saved, but it can't be read again",
      ["type B", "send", "saved", "read fails", "late read A"],
      "B",
      {},
    ],
    // 2. What the server has caught up with doesn't come back.
    [
      "the server had the text, then a newer one",
      ["type B", "close", "read B", "read C", "open"],
      "C",
      {},
    ],
    // 3. Spaces around it.
    ["a space at the end while typing", ["type A "], "A ", { waits: true }],
    [
      "only spaces were added, and it is closed",
      ["type  A ", "close"],
      "A",
      {},
    ],
    [
      "and somebody else saves later",
      ["type  A ", "close", "read C", "open"],
      "C",
      {},
    ],
    ["saved with a space at its end", ["type B ", "send", "saved"], "B", {}],
    [
      "the same, and it can't be read again",
      ["type B ", "send", "saved", "read fails"],
      "B",
      {},
    ],
    [
      "a space typed after that save",
      ["type B", "send", "saved", "type B "],
      "B ",
      { waits: true },
    ],
    [
      "sent with a space, and somebody else saved later",
      ["type B ", "send", "saved", "close", "read C", "open"],
      "C",
      {},
    ],
    [
      "sent with a space, then more typed",
      ["type B ", "send", "type B  D", "saved"],
      "B  D",
      { waits: true },
    ],
    // 4. A failed save compares with what the server has by then.
    [
      "typed back to the start, while somebody else saved and the save failed",
      ["type B", "send", "read C", "type A", "refused"],
      "A",
      { waits: true, clashes: true },
    ],
    [
      "typed back to the start, and the save failed",
      ["type B", "send", "type A", "refused"],
      "A",
      {},
    ],
    [
      "typed back to the start, and the save went through",
      ["type B", "send", "type A", "saved"],
      "A",
      { waits: true },
    ],
    // 5. Two saves at once.
    [
      "the first save's text typed again, while the second is on its way",
      ["type B", "send", "type D", "send", "type B", "saved", "saved"],
      "B",
      { waits: true },
    ],
    [
      "the same, answered the other way round",
      ["type B", "send", "type D", "send", "type B", "saved 2", "saved"],
      "B",
      { waits: true },
    ],
    [
      "and the server did the second save last",
      [...TWO_SAVES, "saved 2", "saved", "read D"],
      "B",
      { waits: true, clashes: true },
    ],
    [
      "and the server did the first save last",
      [...TWO_SAVES, "saved 2", "saved", "read B"],
      "B",
      {},
    ],
    [
      "a read between the two answers doesn't tell yet",
      [...TWO_SAVES, "saved 2", "read B", "saved"],
      "B",
      { waits: true },
    ],
    [
      "no read after them, but a save alone that went through",
      [...TWO_SAVES, "saved 2", "saved", "read fails", "send", "saved"],
      "B",
      {},
    ],
    [
      "the same, and that save was refused",
      [...TWO_SAVES, "saved 2", "saved", "read fails", "send", "refused"],
      "B",
      { waits: true },
    ],
    [
      "a save after that is told apart again",
      [...TWO_SAVES, "saved 2", "saved", "read D", "send", "saved"],
      "B",
      {},
    ],
  ])("%s", (_, story, shows, { waits = false, clashes = false }) => {
    expect(run(story)).toMatchObject({ shows, waits, clashes });
  });

  it("sends what the server has for a field that nobody typed in", () => {
    const after = run(["type B", "read boundaries No."]);
    expect(after).toEqual({
      shows: "B",
      boundaries: "No.",
      waits: true,
      clashes: false,
    });
  });
});

describe("a Soul's text, in every order of up to six events", () => {
  // The promise in plain words, without the store's own state: what was typed
  // last stands there until the person cancels, or until the server has it and
  // no save is on its way. The server saves it without the spaces around it,
  // which counts as having it once the person has sent it like that or closed
  // the panel. After two saves at once only a read tells what the server has, or
  // a save alone.
  const STEPS = [
    "type B",
    "type B ",
    "type A",
    "read C",
    "read B",
    "send",
    "saved",
    "refused",
    "cancel",
    "close",
    "open",
  ];

  function promise(story: string[]) {
    let server = "A";
    let typed: string | null = null;
    let isSent = false;
    let isUnclear = false;
    let isOpen = true;
    let sent: { text: string; isAlone: boolean }[] = [];
    for (const step of story) {
      const [what] = step.split(" ");
      const said = step.slice(what.length + 1);
      if (what === "type") {
        typed = said;
        isSent = false;
      }
      if (what === "read") {
        server = said;
        if (sent.length === 0) isUnclear = false;
      }
      if (what === "send") {
        if (sent.length > 0) isUnclear = true;
        const isAlone = sent.length === 0;
        sent = sent.map(({ text }) => ({ text, isAlone: false }));
        sent.push({ text: typed ?? server, isAlone });
        isSent = true;
      }
      if (what === "saved") {
        const save = sent.shift();
        server = save?.text.trim() ?? server;
        if (save?.isAlone) isUnclear = false;
      }
      if (what === "refused") sent.shift();
      if (what === "cancel") typed = null;
      if (what === "close") isOpen = false;
      if (what === "open") isOpen = true;
      const isThere =
        typed === server || ((isSent || !isOpen) && typed?.trim() === server);
      if (sent.length === 0 && !isUnclear && isThere) typed = null;
    }
    return { shows: typed ?? server, waits: typed !== null };
  }

  it("loses nothing and hides nothing", () => {
    const broken: string[] = [];
    let count = 0;
    function go(story: string[], pending: number, isOpen: boolean) {
      count += 1;
      const { shows, waits } = run(story);
      const promised = promise(story);
      if (shows !== promised.shows || waits !== promised.waits) {
        broken.push(story.join(", "));
      }
      if (story.length === 6) return;
      for (const step of STEPS) {
        const isAnswer = step === "saved" || step === "refused";
        if (isAnswer && pending === 0) continue;
        // The same panel: open, closed, and open again.
        if (step === (isOpen ? "open" : "close")) continue;
        const change = step === "send" ? 1 : isAnswer ? -1 : 0;
        const isOpenNext = step === "open" || (isOpen && step !== "close");
        go([...story, step], pending + change, isOpenNext);
      }
    }
    go([], 0, true);
    expect(broken).toEqual([]);
    expect(count).toBeGreaterThan(50_000);
    // Three seconds of counting, more on a busy machine.
  }, 60_000);
});

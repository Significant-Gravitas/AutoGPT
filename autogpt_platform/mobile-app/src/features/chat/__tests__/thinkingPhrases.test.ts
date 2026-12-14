import {
  KIND_THINKING_PHRASES,
  pickThinkingPhrase,
  THINKING_PHRASES,
} from "../thinkingPhrases";

const ALL_PHRASES = [
  ...THINKING_PHRASES,
  ...Object.values(KIND_THINKING_PHRASES).flatMap((phrases) => phrases ?? []),
];

describe("pickThinkingPhrase", () => {
  it("prefers an unseen phrase matching the active tool kind", () => {
    const phrase = pickThinkingPhrase("web", new Set(), undefined, () => 0);
    expect(KIND_THINKING_PHRASES.web).toContain(phrase);
  });

  it("falls back to the general pool once a kind's phrases have been shown", () => {
    const shown = new Set(KIND_THINKING_PHRASES.web);
    const phrase = pickThinkingPhrase("web", shown, KIND_THINKING_PHRASES.web?.[0], () => 0);
    expect(THINKING_PHRASES).toContain(phrase);
  });

  it("never repeats the current phrase back-to-back even after cycling the whole pool", () => {
    const shown = new Set<string>(THINKING_PHRASES);
    const current = THINKING_PHRASES[0];
    const next = pickThinkingPhrase(null, shown, current, () => 0);
    expect(next).not.toBe(current);
    expect(THINKING_PHRASES).toContain(next);
  });

  it("keeps every phrase short, single-line friendly, and free of banned product terms", () => {
    for (const phrase of ALL_PHRASES) {
      expect(phrase.length).toBeLessThanOrEqual(30);
      expect(phrase.endsWith("…")).toBe(true);
      expect(phrase).not.toMatch(/\b(agent|graph|copilot|autopilot)\b/i);
    }
  });
});

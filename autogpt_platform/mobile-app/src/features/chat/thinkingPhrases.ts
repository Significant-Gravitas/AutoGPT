import type { VisibleStepKind } from "./steps";

export const THINKING_ROTATE_MS = 3200;

export const THINKING_PHRASES = [
  "Noodling on this…",
  "Connecting the dots…",
  "Brewing an answer…",
  "Untangling the threads…",
  "Piecing it together…",
  "Mulling it over…",
  "Rummaging for clues…",
  "Chasing down the details…",
  "Warming up the gears…",
  "Crunching the details…",
  "Following a hunch…",
  "Sorting the signal…",
] as const;

export const KIND_THINKING_PHRASES: Partial<Record<VisibleStepKind, readonly string[]>> = {
  web: ["Scouring the web…", "Surfing for answers…", "Digging up the latest…"],
  file: ["Leafing through files…", "Flipping through pages…"],
  memory: ["Jogging my memory…", "Checking my notes…"],
  computer: ["Tapping at the keyboard…", "Crunching in the terminal…"],
  routine: ["Checking the schedule…", "Lining up the calendar…"],
  team: ["Checking with the team…", "Rounding up the crew…"],
  connect: ["Checking the connection…", "Knocking on the door…"],
  message: ["Checking the thread…", "Catching up on messages…"],
  workflow: ["Pulling the right levers…", "Spinning up the gears…"],
};

function pickFrom(pool: readonly string[], random: () => number) {
  const index = Math.floor(random() * pool.length) % pool.length;
  return pool[index];
}

/**
 * Picks a short, playful status line for the live thinking state. Prefers an
 * unseen line matching the active tool kind, then rotates through the general
 * pool without repeating the current line back-to-back.
 */
export function pickThinkingPhrase(
  kind: VisibleStepKind | null,
  shown: ReadonlySet<string>,
  current?: string,
  random: () => number = Math.random,
) {
  const kindPool = kind ? KIND_THINKING_PHRASES[kind] : undefined;
  if (kindPool) {
    const freshKind = kindPool.filter((phrase) => !shown.has(phrase) && phrase !== current);
    if (freshKind.length > 0) return pickFrom(freshKind, random);
  }

  const freshGeneral = THINKING_PHRASES.filter(
    (phrase) => !shown.has(phrase) && phrase !== current,
  );
  if (freshGeneral.length > 0) return pickFrom(freshGeneral, random);

  const fallback = THINKING_PHRASES.filter((phrase) => phrase !== current);
  return pickFrom(fallback.length > 0 ? fallback : THINKING_PHRASES, random);
}

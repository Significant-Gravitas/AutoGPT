import { duration } from "@/components/styles/motion";

/** How long a jumped-to message and its task card stay marked. */
export const JUMP_HOLD_MS = 1600;
export const JUMP_FADE_MS = duration.slow * 1000;
export const JUMP_ATTRIBUTE = "data-jump-highlight";

export interface ActiveHighlight {
  targets: Element[];
  timers: ReturnType<typeof setTimeout>[];
}

// An outline, not a ring: the card's own soft shadow is a box-shadow, which
// a ring would have to win over. The outline keeps its width while fading,
// so only its colour moves. The card takes focus on arrival, and its
// focus-visible style draws a transparent outline, so the mark names its
// colour under focus-visible too. The mark is grey: brand is kept for
// upgrade and promotion.
const MARK_CLASSES = ["outline-solid", "outline-2", "outline-offset-2"];
const ON_CLASSES = [
  "outline-border-strong",
  "focus-visible:outline-border-strong",
];
const OFF_CLASSES = [
  "outline-transparent",
  "focus-visible:outline-transparent",
];
const FADE_CLASSES = ["transition-colors", "duration-slow", "ease-out"];

export function markTargets(targets: Element[], reduceMotion: boolean) {
  for (const target of targets) {
    if (!reduceMotion) target.classList.add(...FADE_CLASSES);
    target.classList.add(...MARK_CLASSES, ...ON_CLASSES);
    target.setAttribute(JUMP_ATTRIBUTE, "on");
  }
}

/** Drops the mark's colour; with motion it fades over the slow duration. */
export function fadeTargets(targets: Element[]) {
  for (const target of targets) {
    target.classList.remove(...ON_CLASSES);
    target.classList.add(...OFF_CLASSES);
    target.setAttribute(JUMP_ATTRIBUTE, "fading");
  }
}

export function clearTargets(targets: Element[]) {
  for (const target of targets) {
    target.classList.remove(
      ...MARK_CLASSES,
      ...ON_CLASSES,
      ...OFF_CLASSES,
      ...FADE_CLASSES,
    );
    target.removeAttribute(JUMP_ATTRIBUTE);
  }
}

export function presentTargets(targets: (Element | null | undefined)[]) {
  return targets.filter((target): target is Element => Boolean(target));
}

export function stopHighlight(active: { current: ActiveHighlight | null }) {
  const current = active.current;
  if (!current) return;
  current.timers.forEach(clearTimeout);
  clearTargets(current.targets);
  active.current = null;
}

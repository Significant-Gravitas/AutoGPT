import { duration } from "@/components/styles/motion";

/** How long a jumped-to message and its task card stay marked. */
export const JUMP_HOLD_MS = 1600;
export const JUMP_FADE_MS = duration.slow * 1000;
export const JUMP_ATTRIBUTE = "data-jump-highlight";

export interface ActiveHighlight {
  targets: Element[];
  timers: ReturnType<typeof setTimeout>[];
}

const RING_CLASSES = ["ring-2", "ring-brand/40"];
const FADE_CLASSES = ["transition-shadow", "duration-slow", "ease-out"];

export function markTargets(targets: Element[], reduceMotion: boolean) {
  for (const target of targets) {
    if (!reduceMotion) target.classList.add(...FADE_CLASSES);
    target.classList.add(...RING_CLASSES);
    target.setAttribute(JUMP_ATTRIBUTE, "on");
  }
}

/** Drops the ring; with motion it fades over the slow duration. */
export function fadeTargets(targets: Element[]) {
  for (const target of targets) {
    target.classList.remove(...RING_CLASSES);
    target.setAttribute(JUMP_ATTRIBUTE, "fading");
  }
}

export function clearTargets(targets: Element[]) {
  for (const target of targets) {
    target.classList.remove(...RING_CLASSES, ...FADE_CLASSES);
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

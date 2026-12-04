import { useReducedMotion } from "framer-motion";
import { useEffect, useRef } from "react";
import {
  JUMP_FADE_MS,
  JUMP_HOLD_MS,
  fadeTargets,
  markTargets,
  presentTargets,
  stopHighlight,
  type ActiveHighlight,
} from "./jumpHighlight";

/** Scrolls to where a task started and marks it and its card for a moment.
 *  Under reduced motion the page jumps instead of gliding and the mark
 *  comes and goes without a fade. */
export function useTaskJumpHighlight() {
  const reduceMotion = Boolean(useReducedMotion());
  const active = useRef<ActiveHighlight | null>(null);

  useEffect(() => () => stopHighlight(active), []);

  function highlight(targets: (Element | null | undefined)[]) {
    stopHighlight(active);
    const present = presentTargets(targets);
    if (present.length === 0) return false;
    markTargets(present, reduceMotion);
    active.current = {
      targets: present,
      timers: [
        setTimeout(() => fadeTargets(present), JUMP_HOLD_MS),
        setTimeout(
          () => stopHighlight(active),
          JUMP_HOLD_MS + (reduceMotion ? 0 : JUMP_FADE_MS),
        ),
      ],
    };
    return true;
  }

  /** Scrolls the first target into view, then highlights them all. */
  function jumpTo(targets: (Element | null | undefined)[]) {
    const [first] = presentTargets(targets);
    if (!first) return false;
    first.scrollIntoView({
      behavior: reduceMotion ? "auto" : "smooth",
      block: "center",
    });
    return highlight(targets);
  }

  return { highlight, jumpTo };
}

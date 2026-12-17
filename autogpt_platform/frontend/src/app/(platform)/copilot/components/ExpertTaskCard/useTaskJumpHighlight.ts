import { useReducedMotion } from "framer-motion";
import { useEffect, useRef } from "react";
import {
  JUMP_FADE_MS,
  JUMP_HOLD_MS,
  chatScrollTopFor,
  fadeTargets,
  markTargets,
  presentTargets,
  stopHighlight,
  type ActiveHighlight,
} from "./jumpHighlight";

/** Scrolls the chat to where a task started and marks it and its card for
 *  a moment. Only the chat's own scroll area moves, by offset: the wrapper
 *  around it hides its overflow, and a scroll into view would move that too,
 *  leaving the chat pushed up over a blank pane. Under reduced motion the
 *  chat jumps instead of gliding and the mark comes and goes without a
 *  fade. */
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

  /** Scrolls the chat's scroll area to the first target, then highlights
   *  them all. With no scroll area it only highlights. */
  function jumpTo(
    targets: (Element | null | undefined)[],
    scroller: HTMLElement | null,
  ) {
    const [first] = presentTargets(targets);
    if (!first) return false;
    scroller?.scrollTo?.({
      top: chatScrollTopFor(first, scroller),
      behavior: reduceMotion ? "auto" : "smooth",
    });
    return highlight(targets);
  }

  return { jumpTo };
}

"use client";

import { useReducedMotion } from "framer-motion";
import { useEffect, useState } from "react";
import { duration, ease } from "@/components/styles/motion";
import { isKey } from "@/lib/keyboard";

const SHOWN = { opacity: 1, scale: 1 };
const AWAY = { opacity: 0, scale: 0.97 };

/**
 * Lifts a docked view into a dialog over the page and back, without
 * unmounting it, so what it holds (zoom, scroll, a playing video) survives.
 * It opens like a dialog, a short fade and scale up behind a scrim; closing
 * fades it out first and then fades it back in where it was docked, so its
 * content is never seen re-wrapping to the narrow width.
 */
export function useExpandInPlace() {
  const [phase, setPhase] = useState<"docked" | "open" | "closing">("docked");
  const shouldReduceMotion = useReducedMotion();
  const isExpanded = phase !== "docked";

  function collapse() {
    setPhase((current) => (current === "open" ? "closing" : current));
  }

  function toggle() {
    if (phase === "docked") setPhase("open");
    else collapse();
  }

  /** Back to the dock with no motion, for when the view itself is leaving. */
  function reset() {
    setPhase("docked");
  }

  useEffect(() => {
    if (phase !== "open") return;
    function handleKeyDown(event: KeyboardEvent) {
      if (!isKey(event, "Escape") || event.defaultPrevented) return;
      setPhase("closing");
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [phase]);

  // The way out is quicker than the way in: it should never be waited on.
  const seconds = phase === "open" ? duration.base : duration.fast;
  const transition = {
    duration: shouldReduceMotion ? 0 : seconds,
    ease: ease.out,
  };

  return {
    isExpanded,
    /** False again from the moment it starts to close. */
    isOpen: phase === "open",
    toggle,
    collapse,
    reset,
    /** For the view: keyframes, since it stays mounted and each move has to
     *  start from a value it names. */
    viewMotion: {
      initial: false as const,
      animate: {
        open: { opacity: [AWAY.opacity, 1], scale: [AWAY.scale, 1] },
        closing: { opacity: [1, AWAY.opacity], scale: [1, AWAY.scale] },
        docked: { opacity: [0, 1], scale: 1 },
      }[phase],
      transition,
      onAnimationComplete: () => {
        if (phase === "closing") setPhase("docked");
      },
    },
    /** For the scrim behind it, which moves as one with the view. */
    scrimMotion: {
      initial: { opacity: 0 },
      animate: { opacity: phase === "open" ? SHOWN.opacity : 0 },
      transition,
    },
  };
}

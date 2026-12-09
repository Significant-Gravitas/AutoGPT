"use client";

import { useReducedMotion } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { duration, ease } from "@/components/styles/motion";
import { isKey } from "@/lib/keyboard";

const FULL = "inset(0px 0px 0px 0px)";

/** Where the element sits in the window, as the clip that shows only that
 *  much of a box filling the window. */
function clipOf(element: HTMLElement) {
  const rect = element.getBoundingClientRect();
  const right = window.innerWidth - rect.right;
  const bottom = window.innerHeight - rect.bottom;
  return `inset(${rect.top}px ${right}px ${bottom}px ${rect.left}px)`;
}

/**
 * Grows a docked view over the whole window and back. The view jumps to its
 * full size at once and a clip opens from where it was docked, so nothing
 * inside is stretched on the way; closing runs the clip back before the view
 * returns to its dock.
 */
export function useExpandInPlace() {
  /** The dock: it keeps the view's place while the view fills the window. */
  const dockRef = useRef<HTMLDivElement>(null);
  const [phase, setPhase] = useState<"docked" | "open" | "closing">("docked");
  const [dockClip, setDockClip] = useState(FULL);
  const shouldReduceMotion = useReducedMotion();
  const isExpanded = phase !== "docked";

  function expand() {
    if (!dockRef.current) return;
    setDockClip(clipOf(dockRef.current));
    setPhase("open");
  }

  function collapse() {
    if (phase !== "open" || !dockRef.current) return;
    // The dock may have moved since: the window was resized meanwhile.
    setDockClip(clipOf(dockRef.current));
    setPhase("closing");
  }

  /** Back to the dock with no motion, for when the view itself is leaving. */
  function reset() {
    setPhase("docked");
  }

  useEffect(() => {
    if (phase !== "open") return;
    function handleKeyDown(event: KeyboardEvent) {
      if (!isKey(event, "Escape") || event.defaultPrevented) return;
      setDockClip(dockRef.current ? clipOf(dockRef.current) : FULL);
      setPhase("closing");
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [phase]);

  // Opening is slower than closing: the way out should never be waited on.
  const seconds = phase === "closing" ? duration.base : duration.slow;

  return {
    dockRef,
    isExpanded,
    /** True from the click until the view is back in its dock. */
    isOpen: phase === "open",
    toggle: phase === "open" ? collapse : expand,
    reset,
    motionProps: isExpanded
      ? {
          // Keyframes, since the view is already on screen when it opens:
          // each run starts from the clip it names first.
          animate: {
            clipPath: phase === "open" ? [dockClip, FULL] : [FULL, dockClip],
          },
          transition: {
            duration: shouldReduceMotion ? 0 : seconds,
            ease: ease.drawer,
          },
          onAnimationComplete: () => {
            if (phase === "closing") setPhase("docked");
          },
        }
      : { animate: { clipPath: "none" }, transition: { duration: 0 } },
  };
}

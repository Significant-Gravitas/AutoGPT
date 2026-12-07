import { useReducedMotion } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { duration, ease } from "@/components/styles/motion";
import { fitWidth } from "./helpers";

interface Args {
  open: boolean;
  width: number;
  fitToRow: boolean;
  reservedWidth: number;
}

export function useRightPanel({ open, width, fitToRow, reservedWidth }: Args) {
  const panelRef = useRef<HTMLDivElement>(null);
  const [availableWidth, setAvailableWidth] = useState<number | null>(null);
  const [isResizing, setIsResizing] = useState(false);
  const shouldReduceMotion = useReducedMotion();

  // The asked-for width is a preference, not a guarantee: the panel does not
  // shrink, so in a narrow row it would overflow and be clipped on the right.
  // Measuring the row lets it render narrower while the stored width stays
  // untouched and applies again once the row grows.
  useEffect(() => {
    if (!fitToRow || !open || typeof ResizeObserver === "undefined") return;
    const parent = panelRef.current?.parentElement;
    if (!parent) return;
    const update = () => setAvailableWidth(parent.offsetWidth - reservedWidth);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(parent);
    return () => {
      observer.disconnect();
      // Drop the measurement on close so a reopen after the window changed
      // size never renders a frame with a stale width.
      setAvailableWidth(null);
    };
  }, [fitToRow, open, reservedWidth]);

  // Width is the animated property because the panel pushes the main column
  // rather than overlaying it, timed and eased like the left sidebar's own
  // collapse (Sidebar: `duration-slower ease-out`) so the two sides move
  // alike. Dragging the handle bypasses the tween: a queued tween per pointer
  // move would trail the cursor.
  const transition =
    shouldReduceMotion || isResizing
      ? { duration: 0 }
      : { duration: duration.slower, ease: ease.out };

  return {
    panelRef,
    renderedWidth: fitWidth(width, availableWidth),
    transition,
    setIsResizing,
  };
}

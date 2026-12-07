"use client";

import { AnimatePresence, motion } from "framer-motion";
import type { ReactNode } from "react";
import { duration, ease } from "@/components/styles/motion";

// How far a view travels as it enters or leaves, in px.
const TRAVEL = 24;

interface Props {
  /** Changes when the view changes; the old one leaves before the new enters. */
  viewKey: string;
  /** `forward` drills in (new view arrives from the right); `back` returns. */
  direction?: "forward" | "back";
  className?: string;
  children: ReactNode;
}

/** Swaps one view for another in place: the old one fades and slides out,
 *  the new one slides in from the side it was reached from. For drilling
 *  from a summary into a list and back. */
export function SlideSwap({
  viewKey,
  direction = "forward",
  className,
  children,
}: Props) {
  const offset = direction === "forward" ? TRAVEL : -TRAVEL;

  return (
    <AnimatePresence mode="wait" initial={false} custom={offset}>
      <motion.div
        key={viewKey}
        custom={offset}
        variants={{
          enter: (from: number) => ({ opacity: 0, x: from }),
          shown: {
            opacity: 1,
            x: 0,
            transition: { duration: duration.slow, ease: ease.emphasized },
          },
          // The leaving view moves the way the new one came from, read from
          // the latest direction rather than the one it entered with.
          exit: (from: number) => ({
            opacity: 0,
            x: -from,
            transition: { duration: duration.fast, ease: ease.in },
          }),
        }}
        initial="enter"
        animate="shown"
        exit="exit"
        className={className}
      >
        {children}
      </motion.div>
    </AnimatePresence>
  );
}

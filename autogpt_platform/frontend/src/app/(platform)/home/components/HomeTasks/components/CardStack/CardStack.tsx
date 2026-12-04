import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import type { ReactNode } from "react";
import { duration, ease } from "@/components/styles/motion";
import { cn } from "@/lib/utils";

interface Props {
  /** Changes when another card comes to the front; the new one slides in. */
  cardKey: string;
  /** How many cards wait behind this one (the edges drawn under it). */
  behind: number;
  children: ReactNode;
}

/** The current card with the edges of the next ones under it. When a card
 *  is answered the next slides in; with reduced motion it only fades. */
export function CardStack({ cardKey, behind, children }: Props) {
  const reduceMotion = useReducedMotion();
  const enter = reduceMotion ? { opacity: 0 } : { opacity: 0, x: 24 };
  const leave = reduceMotion ? { opacity: 0 } : { opacity: 0, x: -16 };

  return (
    <div className={cn("relative", behind > 0 ? "mb-7" : "mb-4")}>
      {behind > 1 ? (
        <div
          aria-hidden
          className="absolute inset-x-7 -bottom-4 h-10 rounded-b-3xl bg-surface smooth-shadow-ring-sm"
        />
      ) : null}
      {behind > 0 ? (
        <div
          aria-hidden
          className="absolute inset-x-3.5 -bottom-2 h-10 rounded-b-3xl bg-surface smooth-shadow-ring-sm"
        />
      ) : null}
      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={cardKey}
          initial={enter}
          animate={{ opacity: 1, x: 0 }}
          exit={leave}
          transition={{ duration: duration.slow, ease: ease.out }}
          className="relative rounded-3xl shadow-lift"
        >
          {children}
        </motion.div>
      </AnimatePresence>
    </div>
  );
}

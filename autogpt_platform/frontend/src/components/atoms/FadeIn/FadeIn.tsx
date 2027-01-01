"use client";

import { motion, useReducedMotion } from "framer-motion";
import { ReactNode } from "react";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  children: ReactNode;
  onComplete?: () => void;
  className?: string;
}

export function FadeIn({ children, onComplete, className }: Props) {
  const prefersReducedMotion = useReducedMotion();

  const initial = prefersReducedMotion ? { opacity: 0 } : { opacity: 0, y: 12 };

  return (
    <motion.div
      data-slot="fade-in"
      initial={initial}
      // In both: the server's HTML always stands at the offset.
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: duration.slower, ease: ease.out }}
      onAnimationComplete={onComplete}
      className={className}
    >
      {children}
    </motion.div>
  );
}

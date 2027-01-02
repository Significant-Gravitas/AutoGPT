"use client";

import { motion, useReducedMotion, Variants } from "framer-motion";
import { ReactNode } from "react";
import { duration, ease, fadeOnly } from "@/components/styles/motion";

const UNBLURRED_SHOW = {
  opacity: 1,
  y: 0,
  transition: { duration: duration.slower, ease: ease.emphasized },
};
const SHOW = { ...UNBLURRED_SHOW, filter: "blur(0px)" };

const ITEM: Variants = {
  hidden: { opacity: 0, y: 14, filter: "blur(8px)" },
  show: SHOW,
};

const ITEM_UNBLURRED: Variants = {
  hidden: { opacity: 0, y: 14 },
  show: UNBLURRED_SHOW,
};

const ITEM_REDUCED = fadeOnly(SHOW);
const ITEM_UNBLURRED_REDUCED = fadeOnly(UNBLURRED_SHOW);

export function RevealGroup({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div data-slot="reveal-group" className={className}>
      {children}
    </div>
  );
}

// Each item drives its own reveal instead of inheriting a variant from the
// group: variant propagation only reaches children that exist when the
// parent animates, so items mounted later (the mic block returning after
// processing, the subline after the recovery prompt) would render stuck at
// `hidden` — an invisible page with a working headline.
export function RevealItem({
  children,
  className,
  blur = true,
}: {
  children: ReactNode;
  className?: string;
  blur?: boolean;
}) {
  const prefersReducedMotion = useReducedMotion();
  const full = blur ? ITEM : ITEM_UNBLURRED;
  const reduced = blur ? ITEM_REDUCED : ITEM_UNBLURRED_REDUCED;

  return (
    <motion.div
      data-slot="reveal-item"
      variants={prefersReducedMotion ? reduced : full}
      initial="hidden"
      animate="show"
      className={className}
    >
      {children}
    </motion.div>
  );
}

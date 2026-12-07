"use client";

import { useMotionValue, useReducedMotion, useTransform } from "framer-motion";
import { spring } from "@/components/styles/motion";

// Distance from the top edge, where the strap is pinned, down to the clip.
export const STRAP_LENGTH = 72;
// Half the gap between the strap's two ends at the top edge.
export const STRAP_SPREAD = 30;

/** The badge hangs from a strap pinned at the top edge. Dragging the card
 *  moves the clip; the card turns to hang in line with the strap, and on
 *  release a spring carries it back so it swings to rest. */
export function useProfileBadge() {
  const shouldReduceMotion = useReducedMotion();
  const x = useMotionValue(0);
  const y = useMotionValue(0);

  // The clip's place under the pin, which the strap's two lines run to.
  const clipY = useTransform(y, (value) => STRAP_LENGTH + value);
  // In line with the strap: pulled right, the card's foot swings left.
  const rotate = useTransform([x, y], ([offsetX, offsetY]: number[]) => {
    const angle = Math.atan2(offsetX, STRAP_LENGTH + Math.max(offsetY, 0));
    return (-angle * 180) / Math.PI;
  });

  return {
    x,
    y,
    clipY,
    rotate,
    canDrag: !shouldReduceMotion,
    release: {
      bounceStiffness: spring.bouncy.stiffness,
      bounceDamping: spring.bouncy.damping,
    },
  };
}

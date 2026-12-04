import React from "react";

// framer-motion without animation, for the task card tests: motion elements
// render as plain elements and AnimatePresence swaps children at once.
// `reducedMotion.value` sets what useReducedMotion returns.
export const reducedMotion = { value: false };

const MOTION_PROPS = new Set([
  "initial",
  "animate",
  "exit",
  "transition",
  "layout",
  "layoutId",
]);

function makeMotion(tag: string) {
  return React.forwardRef(function MotionElement(
    props: Record<string, unknown>,
    ref: React.Ref<unknown>,
  ) {
    const rest: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(props)) {
      if (!MOTION_PROPS.has(key)) rest[key] = value;
    }
    return React.createElement(tag, { ref, ...rest });
  });
}

export const framerMotionMock = {
  AnimatePresence: ({ children }: { children: React.ReactNode }) => (
    <>{children}</>
  ),
  useReducedMotion: () => reducedMotion.value,
  motion: { div: makeMotion("div"), span: makeMotion("span") },
};

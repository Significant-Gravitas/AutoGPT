"use client";

import { domAnimation, LazyMotion, m } from "framer-motion";
import type { ComputerMood } from "./useComputerFace";

interface Props {
  mood: ComputerMood;
}

const COLUMNS = 7;
const ROWS = 5;
const EYE_COLUMNS = [2, 4];
const OPEN = { y: 1.5, height: 2 };
const SHUT = { y: 2.7, height: 0.3 };

const EYES: Record<ComputerMood, object> = {
  asleep: { animate: SHUT, transition: { duration: 0.3 } },
  // Opening and drooping again until the machine is up.
  waking: {
    animate: {
      y: [SHUT.y, OPEN.y, SHUT.y],
      height: [SHUT.height, OPEN.height, SHUT.height],
    },
    transition: { duration: 1.2, repeat: Infinity, ease: "linear" },
  },
  // Open, with a quick blink near the end of each cycle.
  awake: {
    animate: {
      y: [OPEN.y, OPEN.y, SHUT.y, OPEN.y],
      height: [OPEN.height, OPEN.height, SHUT.height, OPEN.height],
    },
    transition: {
      duration: 4,
      times: [0, 0.93, 0.965, 1],
      repeat: Infinity,
      ease: "linear",
    },
  },
};

/** The computer's face, on its screen: two pixel eyes on a grid. Shut to
 *  slits while it sleeps, open and blinking once it is awake. */
export function ScreenFace({ mood }: Props) {
  const eyes = EYES[mood];
  return (
    <LazyMotion features={domAnimation} strict>
      <svg
        aria-hidden
        viewBox={`0 0 ${COLUMNS} ${ROWS}`}
        preserveAspectRatio="none"
        className="size-full"
      >
        {Array.from({ length: COLUMNS - 1 }, (_, i) => (
          <line
            key={`column-${i}`}
            x1={i + 1}
            x2={i + 1}
            y1={0}
            y2={ROWS}
            vectorEffect="non-scaling-stroke"
            className="stroke-border-base"
          />
        ))}
        {Array.from({ length: ROWS - 1 }, (_, i) => (
          <line
            key={`row-${i}`}
            x1={0}
            x2={COLUMNS}
            y1={i + 1}
            y2={i + 1}
            vectorEffect="non-scaling-stroke"
            className="stroke-border-base"
          />
        ))}
        {EYE_COLUMNS.map((column) => (
          <m.rect
            key={column}
            x={column}
            width={1}
            initial={false}
            className="fill-foreground-base"
            {...eyes}
          />
        ))}
      </svg>
    </LazyMotion>
  );
}

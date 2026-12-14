"use client";

import { SwapFade } from "@/components/atoms/SwapFade/SwapFade";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import {
  GRID_HEIGHT,
  GRID_WIDTH,
  gridBlocks,
  TILE_FACES,
  TILE_HEIGHT,
  TILE_WIDTH,
} from "./helpers";
import { useStepCycle } from "./useStepCycle";

const BLOCKS = gridBlocks();
const STEP_INTERVAL_MS = 2400;

interface Props {
  /** What is being waited for, e.g. "Getting Maria ready". */
  title: string;
  /** What is happening meanwhile, shown one at a time, resting on the last. */
  steps?: string[];
  className?: string;
}

export function BlockGridLoader({ title, steps = [], className }: Props) {
  const step = useStepCycle(steps, STEP_INTERVAL_MS);

  return (
    <div
      role="status"
      aria-live="polite"
      data-slot="block-grid-loader"
      className={cn("flex flex-col items-center gap-5 text-center", className)}
    >
      <div
        aria-hidden
        data-slot="block-grid-loader-grid"
        className="relative h-(--grid-height) w-(--grid-width) shrink-0"
        style={
          {
            "--grid-width": `${GRID_WIDTH}px`,
            "--grid-height": `${GRID_HEIGHT}px`,
          } as React.CSSProperties
        }
      >
        {BLOCKS.map((block) => (
          <svg
            key={block.key}
            data-slot="block-grid-loader-block"
            viewBox={`-1 -1 ${TILE_WIDTH + 2} ${TILE_HEIGHT + 2}`}
            width={TILE_WIDTH + 2}
            height={TILE_HEIGHT + 2}
            className="absolute top-(--block-top) left-(--block-left) animate-block-rise stroke-fill-subtle [animation-delay:var(--block-delay)] motion-reduce:animate-none"
            style={
              {
                "--block-left": `${block.left - 1}px`,
                "--block-top": `${block.top - 1}px`,
                "--block-delay": `${block.delayMs}ms`,
              } as React.CSSProperties
            }
            strokeWidth={1}
            strokeLinejoin="round"
          >
            <polygon points={TILE_FACES.left} className="fill-surface-hover" />
            <polygon
              points={TILE_FACES.right}
              className="fill-surface-active"
            />
            <polygon points={TILE_FACES.top} className="fill-surface" />
          </svg>
        ))}
      </div>
      <div data-slot="block-grid-loader-status" className="flex flex-col gap-1">
        <Text variant="large" weight="medium" tone="primary">
          {title}
        </Text>
        {step ? (
          <SwapFade swapKey={step}>
            <Text variant="body" tone="muted">
              {step}
            </Text>
          </SwapFade>
        ) : null}
      </div>
    </div>
  );
}

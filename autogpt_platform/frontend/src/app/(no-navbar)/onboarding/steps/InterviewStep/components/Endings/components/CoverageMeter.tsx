"use client";

import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import { coveredCount, METER_TOPICS, meterCopy } from "../helpers";

interface Props {
  covered: string[];
  isOver: boolean;
  // The way on, at the line's end: "I'm done" or "Start over".
  action?: ReactNode;
}

// One line above the text box: a dot per topic covered, what is left, and
// the way on.
export function CoverageMeter({ covered, isOver, action }: Props) {
  const done = coveredCount(covered);
  return (
    <div
      role="group"
      aria-label={`${done} of ${METER_TOPICS.length} topics covered`}
      className="flex flex-wrap items-center gap-x-2"
    >
      <span aria-hidden className="flex shrink-0 items-center gap-1">
        {METER_TOPICS.map(([topic], index) => (
          <span
            key={topic}
            data-filled={index < done}
            className={cn(
              "size-[7px] rounded-full border",
              index < done
                ? "border-brand bg-brand"
                : "border-border-base bg-transparent",
            )}
          />
        ))}
      </span>
      <Text
        variant="small"
        tone="muted"
        className="min-w-0 flex-1 truncate whitespace-nowrap"
      >
        {meterCopy(covered, isOver)}
      </Text>
      {action}
    </div>
  );
}

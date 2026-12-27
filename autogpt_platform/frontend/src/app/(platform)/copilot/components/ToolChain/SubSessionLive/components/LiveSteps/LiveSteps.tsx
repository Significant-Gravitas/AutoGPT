"use client";

import { cn } from "@/lib/utils";
import type { ChainRow } from "../../../helpers";
import { RowIcon } from "../../../RowIcon";
import { SwapText } from "../../../SwapText";

interface Props {
  rows: ChainRow[];
}

export function LiveSteps({ rows }: Props) {
  return rows.map((row, i) => {
    const isLastRow = i === rows.length - 1;
    return (
      <div key={row.key} className="flex items-stretch gap-2.5">
        <div className="flex w-6 flex-col items-center">
          <div className="flex size-6 shrink-0 items-center justify-center rounded-full bg-surface-hover">
            <RowIcon row={row} />
          </div>
          {!isLastRow && <div className="w-px flex-1 bg-surface-active" />}
        </div>
        <div className={cn("min-w-0 flex-1 pt-0.5", !isLastRow && "pb-2.5")}>
          <SwapText
            text={row.text}
            shimmer={row.state === "running"}
            className="max-w-full text-body leading-5 text-foreground-secondary"
          />
        </div>
      </div>
    );
  });
}

"use client";

import { useRef, useState, type ReactNode } from "react";
import {
  Tooltip,
  TooltipContent,
  TooltipPortal,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import { truncateForHover } from "../GenericTool/helpers";

/** Whether anything inside *el* is wider than its box, i.e. cut by an
 *  ellipsis. Row labels are cut by CSS, so only the browser knows. */
export function isVisuallyCut(el: HTMLElement | null): boolean {
  if (!el) return false;
  return [el, ...Array.from(el.querySelectorAll<HTMLElement>("*"))].some(
    (node) => node.scrollWidth > node.clientWidth,
  );
}

interface Props {
  /** The whole line, shown on hover. */
  text: string;
  /** The line was already cut in code, so the hover always has more to show. */
  alwaysCut?: boolean;
  children: ReactNode;
}

/** Shows a row's whole line on hover, only when the line is cut, so a short
 *  line doesn't repeat itself in a tooltip. The row keeps its inline text. */
export function HoverFullText({ text, alwaysCut = false, children }: Props) {
  const triggerRef = useRef<HTMLSpanElement>(null);
  const [open, setOpen] = useState(false);

  return (
    <Tooltip
      disableHoverableContent={false}
      open={open}
      onOpenChange={(next) =>
        setOpen(next && (alwaysCut || isVisuallyCut(triggerRef.current)))
      }
    >
      <TooltipTrigger asChild>
        <span ref={triggerRef} className="inline-flex max-w-full min-w-0">
          {children}
        </span>
      </TooltipTrigger>
      <TooltipPortal>
        <TooltipContent
          side="top"
          align="start"
          className={cn(
            "!pointer-events-auto max-h-96 max-w-md overflow-y-auto break-all whitespace-pre-wrap",
            HIDDEN_FROM_REPLAY,
          )}
          // The row is a button around this; a click here is not one on it.
          onClick={(event) => event.stopPropagation()}
          data-testid="tool-full-text"
        >
          {truncateForHover(text)}
        </TooltipContent>
      </TooltipPortal>
    </Tooltip>
  );
}

"use client";

import { AnimatePresence, motion } from "framer-motion";
import type { CSSProperties, ReactNode, Ref } from "react";
import { cn } from "@/lib/utils";
import { RightPanelResizeHandle } from "./components/RightPanelResizeHandle";
import { RIGHT_PANEL_RESERVED_WIDTH } from "./helpers";
import { useRightPanel } from "./useRightPanel";

interface Props {
  open: boolean;
  width: number;
  onWidthChange: (width: number) => void;
  minWidth: number;
  maxWidth?: number;
  /** Space the rest of the row keeps while the panel is dragged or fitted. */
  reservedWidth?: number;
  /** Render narrower than `width` when the row leaves less space. */
  fitToRow?: boolean;
  /** `flat` sits flush against the main column behind a hairline; `card`
   *  floats a bordered card in a gutter. */
  variant?: "flat" | "card";
  as?: "div" | "aside";
  /** The element that holds the content, e.g. to show it fullscreen. */
  contentRef?: Ref<HTMLDivElement>;
  /** The content fills the screen, so it stops following the panel's width. */
  isFullscreen?: boolean;
  /** The edge of the row the panel docks to; the resize handle sits on the
   *  opposite edge and the open/close motion is mirrored. */
  side?: "left" | "right";
  className?: string;
  children: ReactNode;
}

// The card's gutter: p-2 on the right, pl-1 on the left.
const CARD_GUTTER = "0.75rem";

export function RightPanel({
  open,
  width,
  onWidthChange,
  minWidth,
  maxWidth,
  reservedWidth = RIGHT_PANEL_RESERVED_WIDTH,
  fitToRow = false,
  variant = "flat",
  as = "div",
  contentRef,
  isFullscreen = false,
  side = "right",
  className,
  children,
  ...rest
}: Props) {
  const { panelRef, renderedWidth, transition, setIsResizing } = useRightPanel({
    open,
    width,
    fitToRow,
    reservedWidth,
  });
  const Panel = as === "aside" ? motion.aside : motion.div;
  const isCard = variant === "card";
  const isLeft = side === "left";

  function getContentWidth() {
    if (isFullscreen) return "100%";
    if (isCard) return `calc(${renderedWidth}px - ${CARD_GUTTER})`;
    return `${renderedWidth}px`;
  }

  return (
    <AnimatePresence initial={false}>
      {open && (
        <Panel
          {...rest}
          ref={panelRef}
          data-right-panel
          initial={{ width: 0 }}
          animate={{ width: renderedWidth }}
          exit={{ width: 0 }}
          transition={transition}
          className={cn(
            "relative h-full shrink-0 bg-shell",
            !isCard &&
              (isLeft
                ? "border-r border-r-border-base"
                : "border-l border-l-border-base"),
            className,
          )}
        >
          {/* Sibling of the clip, not a child of it: the handle straddles the
              panel's edge, so clipping it here would halve the drag target. */}
          <RightPanelResizeHandle
            width={renderedWidth}
            onWidthChange={onWidthChange}
            onResizingChange={setIsResizing}
            minWidth={minWidth}
            maxWidth={maxWidth}
            reservedWidth={reservedWidth}
            side={side}
          />
          {/* A left panel pins its content to the moving (right) edge, so
              it slides in mirrored. */}
          <div
            className={cn(
              "h-full overflow-hidden",
              isLeft && "flex justify-end",
              isCard && (isLeft ? "p-2 pr-1" : "p-2 pl-1"),
            )}
          >
            {/* Fixed inner width: the content keeps its final layout while
                the shell widens, so nothing reflows mid-animation. The inner
                is wider than the shell for the whole tween, and the clip
                above is what stops it spilling over the main column. */}
            <div
              ref={contentRef}
              style={{ "--panel-width": getContentWidth() } as CSSProperties}
              className={cn(
                "flex h-full min-h-0 w-(--panel-width) flex-col overflow-hidden",
                isCard &&
                  "rounded-xl border border-border-base bg-surface shadow-sm [&:fullscreen]:rounded-none [&:fullscreen]:border-0",
              )}
            >
              {children}
            </div>
          </div>
        </Panel>
      )}
    </AnimatePresence>
  );
}

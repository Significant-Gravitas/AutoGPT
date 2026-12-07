"use client";

import { useEffect, useRef, useState } from "react";
import {
  Tooltip,
  TooltipContent,
  TooltipPortal,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import {
  RESIZE_EDGE_POINTER_Y,
  resizeEdgeHighlightClass,
  trackResizeEdgePointer,
} from "@/components/molecules/Sidebar/resize-edge";
import { isKey } from "@/lib/keyboard";
import { cn } from "@/lib/utils";
import {
  RIGHT_PANEL_KEYBOARD_STEP,
  RIGHT_PANEL_RESERVED_WIDTH,
} from "../helpers";
import { useRightPanelDrag } from "./useRightPanelDrag";

const TOOLTIP_DELAY = 400;

interface Props {
  /** The panel's width now, for assistive technology. */
  width?: number;
  onWidthChange: (width: number) => void;
  minWidth: number;
  maxWidth?: number;
  /** Space kept for everything else in the row (the main column and the left rail). */
  reservedWidth?: number;
  /** Lets an animated panel drop its width transition while the user drags:
   *  otherwise every pointer move would queue a tween and the handle would
   *  trail the cursor. */
  onResizingChange?: (isResizing: boolean) => void;
  /** The edge the panel docks to; the handle sits on the other one. */
  side?: "left" | "right";
}

// The panel's left edge, dragged to resize it. It looks and behaves like the
// app sidebar's edge: a stretch of it lights up at the pointer.
export function RightPanelResizeHandle({
  width,
  onWidthChange,
  minWidth,
  maxWidth,
  reservedWidth = RIGHT_PANEL_RESERVED_WIDTH,
  onResizingChange,
  side = "right",
}: Props) {
  const isLeft = side === "left";
  const handleRef = useRef<HTMLDivElement>(null);
  const tooltipTimer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const [isTooltipOpen, setIsTooltipOpen] = useState(false);
  const { isDragging, onPointerDown, onPointerUp, resizeBy } =
    useRightPanelDrag({
      onWidthChange,
      minWidth,
      maxWidth,
      reservedWidth,
      onResizingChange,
      side,
    });

  useEffect(() => {
    handleRef.current?.style.setProperty(RESIZE_EDGE_POINTER_Y, "50%");
    return () => clearTimeout(tooltipTimer.current);
  }, []);

  function hideTooltip() {
    clearTimeout(tooltipTimer.current);
    setIsTooltipOpen(false);
  }

  function handlePointerEnter(event: React.PointerEvent<HTMLDivElement>) {
    trackResizeEdgePointer(event);
    clearTimeout(tooltipTimer.current);
    tooltipTimer.current = setTimeout(
      () => setIsTooltipOpen(true),
      TOOLTIP_DELAY,
    );
  }

  function handlePointerDown(event: React.PointerEvent<HTMLDivElement>) {
    hideTooltip();
    onPointerDown(event);
  }

  function handleKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    // The arrow that points away from the docked edge widens the panel.
    const widen = isLeft ? "ArrowRight" : "ArrowLeft";
    const narrow = isLeft ? "ArrowLeft" : "ArrowRight";
    if (isKey(event, widen)) {
      event.preventDefault();
      resizeBy(event.currentTarget, RIGHT_PANEL_KEYBOARD_STEP);
      return;
    }
    if (isKey(event, narrow)) {
      event.preventDefault();
      resizeBy(event.currentTarget, -RIGHT_PANEL_KEYBOARD_STEP);
    }
  }

  return (
    <div
      ref={handleRef}
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize panel"
      aria-valuenow={width}
      aria-valuemin={minWidth}
      aria-valuemax={maxWidth}
      tabIndex={0}
      data-resizing={isDragging}
      onPointerEnter={handlePointerEnter}
      onPointerLeave={hideTooltip}
      onPointerMove={trackResizeEdgePointer}
      onPointerDown={handlePointerDown}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
      onKeyDown={handleKeyDown}
      className={cn(
        "absolute inset-y-0 z-raised w-4 cursor-col-resize touch-none outline-none",
        isLeft ? "right-0 translate-x-1/2" : "left-0 -translate-x-1/2",
        resizeEdgeHighlightClass,
      )}
    >
      <Tooltip open={isTooltipOpen && !isDragging}>
        <TooltipTrigger asChild>
          <span
            aria-hidden
            className={cn(
              "pointer-events-none absolute top-(--sidebar-handle-y) size-px",
              isLeft ? "right-0" : "left-0",
            )}
          />
        </TooltipTrigger>
        <TooltipPortal>
          <TooltipContent
            side={isLeft ? "right" : "left"}
            sideOffset={12}
            updatePositionStrategy="always"
          >
            Drag to resize panel
          </TooltipContent>
        </TooltipPortal>
      </Tooltip>
    </div>
  );
}

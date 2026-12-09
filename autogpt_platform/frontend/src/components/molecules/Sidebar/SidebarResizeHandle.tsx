"use client";

import * as React from "react";

import {
  Tooltip,
  TooltipContent,
  TooltipPortal,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { isKey } from "@/lib/keyboard";
import { cn } from "@/lib/utils";
import {
  isRightSide,
  type SidebarResizeContextValue,
} from "./useSidebarResize";

// Pixels one arrow-key press moves the edge.
const KEYBOARD_STEP = 16;
const TOOLTIP_DELAY = 400;
// Where along the edge the highlight and the tooltip sit: at the pointer, or
// half-way down for the keyboard.
const POINTER_Y = "--sidebar-handle-y";

interface Props {
  resize: SidebarResizeContextValue;
  toggle: () => void;
  className?: string;
}

export function SidebarResizeHandle({ resize, toggle, className }: Props) {
  const handleRef = React.useRef<HTMLDivElement>(null);
  const tooltipTimer = React.useRef<ReturnType<typeof setTimeout>>(undefined);
  const [isTooltipOpen, setIsTooltipOpen] = React.useState(false);

  React.useEffect(() => {
    handleRef.current?.style.setProperty(POINTER_Y, "50%");
    return () => clearTimeout(tooltipTimer.current);
  }, []);

  function trackPointer(event: React.PointerEvent<HTMLDivElement>) {
    const top = event.currentTarget.getBoundingClientRect().top;
    event.currentTarget.style.setProperty(
      POINTER_Y,
      `${event.clientY - top}px`,
    );
  }

  function hideTooltip() {
    clearTimeout(tooltipTimer.current);
    setIsTooltipOpen(false);
  }

  function handlePointerEnter(event: React.PointerEvent<HTMLDivElement>) {
    trackPointer(event);
    clearTimeout(tooltipTimer.current);
    tooltipTimer.current = setTimeout(
      () => setIsTooltipOpen(true),
      TOOLTIP_DELAY,
    );
  }

  function handlePointerDown(event: React.PointerEvent<HTMLDivElement>) {
    hideTooltip();
    resize.onPointerDown(event);
  }

  function handlePointerMove(event: React.PointerEvent<HTMLDivElement>) {
    trackPointer(event);
    resize.onPointerMove(event);
  }

  function handleKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    // The arrow that points away from the sidebar widens it.
    const towardRight = isRightSide(event.currentTarget)
      ? -KEYBOARD_STEP
      : KEYBOARD_STEP;
    if (isKey(event, "ArrowLeft")) {
      event.preventDefault();
      resize.resizeBy(-towardRight);
      return;
    }
    if (isKey(event, "ArrowRight")) {
      event.preventDefault();
      resize.resizeBy(towardRight);
      return;
    }
    if (isKey(event, "Enter", " ")) {
      event.preventDefault();
      toggle();
    }
  }

  return (
    <div
      ref={handleRef}
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize sidebar"
      aria-valuenow={resize.valueNow}
      aria-valuemin={resize.valueMin}
      aria-valuemax={resize.valueMax}
      tabIndex={0}
      data-sidebar="rail"
      data-resizing={resize.isResizing}
      onPointerEnter={handlePointerEnter}
      onPointerLeave={hideTooltip}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={resize.onPointerUp}
      onPointerCancel={resize.onPointerCancel}
      onKeyDown={handleKeyDown}
      className={cn(
        "absolute inset-y-0 z-sticky hidden w-4 -translate-x-1/2 cursor-col-resize touch-none outline-none group-data-[side=left]:-right-4 group-data-[side=right]:left-0 sm:flex",
        // A short stretch of the edge lights up where the pointer is.
        "after:pointer-events-none after:absolute after:top-(--sidebar-handle-y) after:left-1/2 after:h-40 after:w-px after:-translate-y-1/2 after:bg-info after:mask-y-from-75% after:opacity-0 after:transition-opacity after:duration-fast hover:after:opacity-100 focus-visible:after:opacity-100 data-[resizing=true]:after:opacity-100",
        className,
      )}
    >
      <Tooltip open={isTooltipOpen && !resize.isResizing}>
        <TooltipTrigger asChild>
          <span
            aria-hidden
            className="pointer-events-none absolute top-(--sidebar-handle-y) right-0 size-px"
          />
        </TooltipTrigger>
        <TooltipPortal>
          <TooltipContent
            side="right"
            sideOffset={12}
            updatePositionStrategy="always"
          >
            Drag to resize sidebar
          </TooltipContent>
        </TooltipPortal>
      </Tooltip>
    </div>
  );
}

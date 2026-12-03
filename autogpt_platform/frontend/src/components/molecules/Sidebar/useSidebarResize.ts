"use client";

import * as React from "react";

import {
  clamp,
  getLabelOpacity,
  getSidebarWidthStyle,
  readResizeLimits,
  type SidebarResizeLimits,
} from "./helpers";
import { SIDEBAR_WIDTH_COOKIE_NAME } from "./sidebar-cookie";

const COOKIE_MAX_AGE = 60 * 60 * 24 * 365;
// Pointer travel, in pixels, before a press on the handle counts as a drag.
const DRAG_SLOP = 3;

interface Drag {
  startX: number;
  // Where the pointer took hold, measured from the sidebar's own edge.
  grabOffset: number;
  limits: SidebarResizeLimits;
  moved: boolean;
  width: number | undefined;
}

interface Args {
  enabled: boolean;
  open: boolean;
  setOpen: (open: boolean) => void;
  toggle: () => void;
  defaultWidth: number | undefined;
}

export interface SidebarResizeContextValue {
  isResizing: boolean;
  valueNow: number | undefined;
  valueMin: number | undefined;
  valueMax: number | undefined;
  onPointerDown: (event: React.PointerEvent<HTMLElement>) => void;
  onPointerMove: (event: React.PointerEvent<HTMLElement>) => void;
  onPointerUp: (event: React.PointerEvent<HTMLElement>) => void;
  onPointerCancel: () => void;
  resizeBy: (delta: number) => void;
}

export const SidebarResizeContext =
  React.createContext<SidebarResizeContextValue | null>(null);

function persistWidth(width: number) {
  document.cookie = `${SIDEBAR_WIDTH_COOKIE_NAME}=${width}; path=/; max-age=${COOKIE_MAX_AGE}`;
}

export function useSidebarResize({
  enabled,
  open,
  setOpen,
  toggle,
  defaultWidth,
}: Args) {
  const wrapperRef = React.useRef<HTMLDivElement | null>(null);
  const drag = React.useRef<Drag | null>(null);
  const [width, setWidth] = React.useState(defaultWidth);
  const [dragWidth, setDragWidth] = React.useState<number | null>(null);
  const [limits, setLimits] = React.useState<SidebarResizeLimits>();

  React.useEffect(() => {
    if (!enabled) {
      // Turned off mid-drag (the window shrank to a phone's width): drop the
      // drag, or its width would outlive it.
      drag.current = null;
      setDragWidth(null);
      return;
    }
    if (!wrapperRef.current) return;
    setLimits(readResizeLimits(wrapperRef.current));
  }, [enabled]);

  function commitWidth(next: number) {
    const rounded = Math.round(next);
    setWidth(rounded);
    persistWidth(rounded);
  }

  function onPointerDown(event: React.PointerEvent<HTMLElement>) {
    if (event.button !== 0 || !wrapperRef.current) return;
    const current = readResizeLimits(wrapperRef.current) ?? limits;
    if (!current) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture?.(event.pointerId);
    const shown = open
      ? clamp(width ?? current.base, current.min, current.max)
      : current.rail;
    drag.current = {
      startX: event.clientX,
      grabOffset: event.clientX - shown,
      limits: current,
      moved: false,
      width: undefined,
    };
  }

  function onPointerMove(event: React.PointerEvent<HTMLElement>) {
    const current = drag.current;
    if (!current) return;
    if (
      !current.moved &&
      Math.abs(event.clientX - current.startX) < DRAG_SLOP
    ) {
      return;
    }
    current.moved = true;
    const next = clamp(
      event.clientX - current.grabOffset,
      current.limits.rail,
      current.limits.max,
    );
    if (!open && next >= current.limits.min) setOpen(true);
    current.width = next;
    setDragWidth(next);
  }

  function onPointerUp(event: React.PointerEvent<HTMLElement>) {
    const current = drag.current;
    drag.current = null;
    if (!current) return;
    event.currentTarget.releasePointerCapture?.(event.pointerId);
    setDragWidth(null);
    if (!current.moved) {
      toggle();
      return;
    }
    if (current.width === undefined) return;
    if (current.width < current.limits.min) {
      if (open) setOpen(false);
      return;
    }
    commitWidth(current.width);
  }

  function onPointerCancel() {
    drag.current = null;
    setDragWidth(null);
  }

  function resizeBy(delta: number) {
    if (!limits) return;
    if (!open) {
      if (delta > 0) setOpen(true);
      return;
    }
    const next = clamp(width ?? limits.base, limits.min, limits.max) + delta;
    if (next < limits.min) {
      setOpen(false);
      return;
    }
    commitWidth(Math.min(next, limits.max));
  }

  const isResizing = dragWidth !== null;
  const activeLimits = drag.current?.limits ?? limits;
  // Dragged under the snap width: it already shows the rail's layout, at the
  // dragged width, so letting go changes nothing but the width.
  const isNarrow =
    dragWidth !== null && !!activeLimits && dragWidth < activeLimits.min;

  function getWidthStyle() {
    if (dragWidth !== null) return `${dragWidth}px`;
    if (width !== undefined) return getSidebarWidthStyle(width);
    return undefined;
  }

  function getValueNow() {
    if (!limits) return undefined;
    if (dragWidth !== null) return Math.round(dragWidth);
    if (!open) return limits.rail;
    return Math.round(clamp(width ?? limits.base, limits.min, limits.max));
  }

  const context: SidebarResizeContextValue | null = enabled
    ? {
        isResizing,
        valueNow: getValueNow(),
        valueMin: limits?.rail,
        valueMax: limits?.max,
        onPointerDown,
        onPointerMove,
        onPointerUp,
        onPointerCancel,
        resizeBy,
      }
    : null;

  return {
    wrapperRef,
    context,
    isResizing,
    isNarrow,
    railWidthStyle: isNarrow ? `${dragWidth}px` : undefined,
    widthStyle: enabled ? getWidthStyle() : undefined,
    labelOpacity:
      dragWidth !== null && activeLimits
        ? getLabelOpacity(dragWidth, activeLimits)
        : 1,
  };
}

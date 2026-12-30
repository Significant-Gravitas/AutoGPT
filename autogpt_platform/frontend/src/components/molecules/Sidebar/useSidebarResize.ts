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
  // The pointer that started it; other pointers on the handle are ignored.
  pointerId: number;
  startX: number;
  // The sidebar's width when the pointer took hold.
  startWidth: number;
  // 1 when dragging right widens it; -1 for a sidebar on the right.
  direction: 1 | -1;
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
  onPointerCancel: (event: React.PointerEvent<HTMLElement>) => void;
  resizeBy: (delta: number) => void;
}

export const SidebarResizeContext =
  React.createContext<SidebarResizeContextValue | null>(null);

// The handle sits inside the sidebar, which carries its side.
export function isRightSide(handle: HTMLElement) {
  return handle.closest("[data-side]")?.getAttribute("data-side") === "right";
}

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

  // The sidebar's width on screen now, which mid-glide is not the width it
  // is heading for.
  function getRenderedWidth() {
    const panel = wrapperRef.current?.querySelector<HTMLElement>(
      "[data-sidebar=sidebar]",
    )?.parentElement;
    const rendered = panel?.getBoundingClientRect().width;
    return rendered ? rendered : undefined;
  }

  function onPointerDown(event: React.PointerEvent<HTMLElement>) {
    if (event.button !== 0 || !wrapperRef.current || drag.current) return;
    const current = readResizeLimits(wrapperRef.current) ?? limits;
    if (!current) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture?.(event.pointerId);
    const settled = open
      ? clamp(width ?? current.base, current.min, current.max)
      : current.rail;
    drag.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startWidth: getRenderedWidth() ?? settled,
      direction: isRightSide(event.currentTarget) ? -1 : 1,
      limits: current,
      moved: false,
      width: undefined,
    };
  }

  function onPointerMove(event: React.PointerEvent<HTMLElement>) {
    const current = drag.current;
    if (!current || event.pointerId !== current.pointerId) return;
    if (
      !current.moved &&
      Math.abs(event.clientX - current.startX) < DRAG_SLOP
    ) {
      return;
    }
    current.moved = true;
    const next = clamp(
      current.startWidth + current.direction * (event.clientX - current.startX),
      current.limits.rail,
      current.limits.max,
    );
    current.width = next;
    setDragWidth(next);
  }

  // The open state, and its cookie, change only here: a drag that is
  // cancelled leaves the sidebar as it was.
  function onPointerUp(event: React.PointerEvent<HTMLElement>) {
    const current = drag.current;
    if (!current || event.pointerId !== current.pointerId) return;
    drag.current = null;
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
    if (!open) setOpen(true);
    commitWidth(current.width);
  }

  function onPointerCancel(event: React.PointerEvent<HTMLElement>) {
    if (event.pointerId !== drag.current?.pointerId) return;
    drag.current = null;
    setDragWidth(null);
  }

  function resizeBy(delta: number) {
    const current =
      (wrapperRef.current && readResizeLimits(wrapperRef.current)) ?? limits;
    if (!current) return;
    if (current !== limits) setLimits(current);
    if (!open) {
      if (delta > 0) setOpen(true);
      return;
    }
    const next = clamp(width ?? current.base, current.min, current.max) + delta;
    if (next < current.min) {
      setOpen(false);
      return;
    }
    commitWidth(Math.min(next, current.max));
  }

  const isResizing = dragWidth !== null;
  const activeLimits = drag.current?.limits ?? limits;
  // Dragged under the snap width: it already shows the rail's layout, at the
  // dragged width, so letting go changes nothing but the width.
  const isNarrow =
    dragWidth !== null && !!activeLimits && dragWidth < activeLimits.min;
  // While dragging, the layout follows the dragged width, not `open`.
  const isShownOpen = dragWidth !== null ? !isNarrow : open;

  function getWidthStyle() {
    if (dragWidth !== null) return `${dragWidth}px`;
    if (width !== undefined) return getSidebarWidthStyle(width);
    return undefined;
  }

  function getValueNow() {
    if (!activeLimits) return undefined;
    if (dragWidth !== null) return dragWidth;
    if (!open) return activeLimits.rail;
    return clamp(
      width ?? activeLimits.base,
      activeLimits.min,
      activeLimits.max,
    );
  }

  const context: SidebarResizeContextValue | null = enabled
    ? {
        isResizing,
        valueNow: getValueNow(),
        valueMin: activeLimits?.rail,
        valueMax: activeLimits?.max,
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
    isShownOpen,
    railWidthStyle: isNarrow ? `${dragWidth}px` : undefined,
    widthStyle: enabled ? getWidthStyle() : undefined,
    labelOpacity:
      dragWidth !== null && activeLimits
        ? getLabelOpacity(dragWidth, activeLimits)
        : 1,
  };
}

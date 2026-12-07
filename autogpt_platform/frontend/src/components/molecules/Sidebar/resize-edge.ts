import type * as React from "react";

// Where along a draggable edge the highlight and the tooltip sit: at the
// pointer, or half-way down for the keyboard.
export const RESIZE_EDGE_POINTER_Y = "--sidebar-handle-y";

// A short stretch of the edge lights up where the pointer is. The handle sets
// `data-resizing` while it is dragged.
export const resizeEdgeHighlightClass =
  "after:pointer-events-none after:absolute after:top-(--sidebar-handle-y) after:left-1/2 after:h-40 after:w-px after:-translate-y-1/2 after:bg-info after:mask-y-from-75% after:opacity-0 after:transition-opacity after:duration-fast hover:after:opacity-100 focus-visible:after:opacity-100 data-[resizing=true]:after:opacity-100";

export function trackResizeEdgePointer(event: React.PointerEvent<HTMLElement>) {
  const top = event.currentTarget.getBoundingClientRect().top;
  event.currentTarget.style.setProperty(
    RESIZE_EDGE_POINTER_Y,
    `${event.clientY - top}px`,
  );
}

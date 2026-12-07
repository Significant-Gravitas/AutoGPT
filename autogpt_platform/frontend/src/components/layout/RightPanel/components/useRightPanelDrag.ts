import { useEffect, useInsertionEffect, useRef, useState } from "react";
import { clampPanelWidth, RIGHT_PANEL_ATTRIBUTE } from "../helpers";

interface Args {
  onWidthChange: (width: number) => void;
  minWidth: number;
  maxWidth: number | undefined;
  reservedWidth: number;
  onResizingChange: ((isResizing: boolean) => void) | undefined;
  side?: "left" | "right";
}

// A drag reports at most one width per animation frame: pointer moves arrive
// faster than the screen paints, and every width written re-renders the panel.
interface PendingWidth {
  width: number | null;
  frame: number | null;
}

// Reports the pending width, if any, and cancels its scheduled frame. Called
// once per frame during a drag, and on pointer up/cancel/unmount before the
// drag ends, so the panel applies the last width with its tween still off.
function commitPendingWidth(
  pending: PendingWidth,
  onWidthChange: (width: number) => void,
) {
  if (pending.frame != null) {
    cancelAnimationFrame(pending.frame);
    pending.frame = null;
  }
  const width = pending.width;
  pending.width = null;
  if (width != null) onWidthChange(width);
}

// The panel the handle sits in, and the row that panel sits in.
function measure(handle: HTMLElement, fallbackWidth: number) {
  const panel = handle.closest<HTMLElement>(`[${RIGHT_PANEL_ATTRIBUTE}]`);
  const panelWidth = panel?.offsetWidth ?? fallbackWidth;
  const rowWidth =
    panel?.parentElement?.offsetWidth ??
    (typeof window !== "undefined" ? window.innerWidth : panelWidth);
  return { panelWidth, rowWidth };
}

export function useRightPanelDrag({
  onWidthChange,
  minWidth,
  maxWidth,
  reservedWidth,
  onResizingChange,
  side = "right",
}: Args) {
  const [isDragging, setIsDragging] = useState(false);
  const startXRef = useRef(0);
  const startWidthRef = useRef(0);
  const rowWidthRef = useRef(0);
  const pointerIDRef = useRef<number | null>(null);
  const pendingRef = useRef<PendingWidth>({ width: null, frame: null });
  const latest = useRef({ onWidthChange, minWidth, maxWidth, reservedWidth });
  const onResizingChangeRef = useRef(onResizingChange);
  useInsertionEffect(() => {
    latest.current = { onWidthChange, minWidth, maxWidth, reservedWidth };
    onResizingChangeRef.current = onResizingChange;
  });

  useEffect(() => {
    onResizingChangeRef.current?.(isDragging);
  }, [isDragging]);
  // A panel closed mid-drag unmounts the handle before the pointer comes up:
  // say the drag ended, or the panel opens at zero duration the next time.
  useEffect(() => () => onResizingChangeRef.current?.(false), []);

  function clamp(width: number, rowWidth: number) {
    return clampPanelWidth(width, { ...latest.current, rowWidth });
  }

  // Document-level pointer listeners bound only while dragging, torn down on
  // unmount so closing the panel mid-drag is safe.
  useEffect(() => {
    if (!isDragging) return;
    const pending = pendingRef.current;

    function handlePointerMove(moveEvent: PointerEvent) {
      // A right panel widens as its left edge moves left; a left panel as
      // its right edge moves right.
      const moved = moveEvent.clientX - startXRef.current;
      const delta = side === "left" ? moved : -moved;
      pending.width = clampPanelWidth(startWidthRef.current + delta, {
        ...latest.current,
        rowWidth: rowWidthRef.current,
      });
      if (pending.frame != null) return;
      pending.frame = requestAnimationFrame(() => {
        pending.frame = null;
        commitPendingWidth(pending, latest.current.onWidthChange);
      });
    }

    function handlePointerUp() {
      commitPendingWidth(pending, latest.current.onWidthChange);
      setIsDragging(false);
    }

    document.addEventListener("pointermove", handlePointerMove);
    document.addEventListener("pointerup", handlePointerUp);
    document.addEventListener("pointercancel", handlePointerUp);
    return () => {
      document.removeEventListener("pointermove", handlePointerMove);
      document.removeEventListener("pointerup", handlePointerUp);
      document.removeEventListener("pointercancel", handlePointerUp);
      // Closing the panel mid-drag still keeps the last width.
      commitPendingWidth(pending, latest.current.onWidthChange);
    };
  }, [isDragging, side]);

  function onPointerDown(e: React.PointerEvent<HTMLDivElement>) {
    e.preventDefault();
    const { panelWidth, rowWidth } = measure(e.currentTarget, minWidth);
    startXRef.current = e.clientX;
    startWidthRef.current = panelWidth;
    rowWidthRef.current = rowWidth;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
      pointerIDRef.current = e.pointerId;
    } catch {
      // Non-supporting environments (older test DOMs): safe to ignore.
    }
    setIsDragging(true);
  }

  function onPointerUp(e: React.PointerEvent<HTMLDivElement>) {
    if (pointerIDRef.current != null) {
      try {
        e.currentTarget.releasePointerCapture(pointerIDRef.current);
      } catch {
        // Capture may already be released.
      }
      pointerIDRef.current = null;
    }
    commitPendingWidth(pendingRef.current, latest.current.onWidthChange);
    setIsDragging(false);
  }

  // Moves the edge from the keyboard; a positive delta widens the panel.
  function resizeBy(handle: HTMLElement, delta: number) {
    const { panelWidth, rowWidth } = measure(handle, minWidth);
    const next = clamp(panelWidth + delta, rowWidth);
    if (next !== panelWidth) onWidthChange(next);
  }

  return { isDragging, onPointerDown, onPointerUp, resizeBy };
}

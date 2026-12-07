import { useEffect, useRef } from "react";
import { useBuilderDockStore } from "../../stores/builderDockStore";

// Measures the row the canvas and the docked panels share, so the panels can
// be fitted to it as the window changes size.
export function useBuilderDockRow() {
  const rowRef = useRef<HTMLDivElement>(null);
  const setRowWidth = useBuilderDockStore((s) => s.setRowWidth);

  useEffect(() => {
    const row = rowRef.current;
    if (!row || typeof ResizeObserver === "undefined") return;
    const update = () => setRowWidth(row.offsetWidth || null);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(row);
    return () => {
      observer.disconnect();
      setRowWidth(null);
    };
  }, [setRowWidth]);

  return rowRef;
}

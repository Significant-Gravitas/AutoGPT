import { useState } from "react";
import type { LayoutChangeEvent } from "react-native";

import { fitColumns, naturalColumnWidths, totalWidth } from "./helpers";

interface Args {
  columns: number;
  /** Header included. */
  rows: number;
}

export function useMarkdownTable({ columns, rows }: Args) {
  const [availableWidth, setAvailableWidth] = useState(0);
  const [cellWidths, setCellWidths] = useState<Record<string, number>>({});
  const [isSheetOpen, setIsSheetOpen] = useState(false);

  const natural = naturalColumnWidths(cellWidths, columns, rows);
  // The container and the cells report their sizes in the same layout pass.
  const isSized = availableWidth > 0;
  const widths = isSized ? fitColumns(natural, availableWidth) : natural;
  // Squeezing every wide column to its minimum still didn't fit.
  const isWide = isSized && totalWidth(widths) > availableWidth;

  function handleContainerLayout(event: LayoutChangeEvent) {
    setAvailableWidth(Math.floor(event.nativeEvent.layout.width));
  }

  function handleCellLayout(key: string, event: LayoutChangeEvent) {
    // Rounded up, and a point for the cell's border, so the text never wraps
    // because of a fraction.
    const width = Math.ceil(event.nativeEvent.layout.width) + 1;
    setCellWidths((current) =>
      current[key] === width ? current : { ...current, [key]: width },
    );
  }

  function openSheet() {
    setIsSheetOpen(true);
  }

  function closeSheet() {
    setIsSheetOpen(false);
  }

  return {
    natural,
    widths,
    isSized,
    isWide,
    isSheetOpen,
    handleContainerLayout,
    handleCellLayout,
    openSheet,
    closeSheet,
  };
}

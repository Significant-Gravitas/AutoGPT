/** The narrowest a squeezed column gets, so its wrapped text keeps a few words a line. */
export const MIN_COLUMN_WIDTH = 96;

/** Row 0 is the header; the body rows follow from 1. */
export function cellKey(row: number, column: number) {
  return `${row}:${column}`;
}

/**
 * Each column's width with nothing wrapped: its widest measured cell, or the
 * minimum until one of its cells is measured.
 */
export function naturalColumnWidths(
  cellWidths: Record<string, number>,
  columns: number,
  rows: number,
): number[] {
  const widths: number[] = Array(columns).fill(0);
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const width = cellWidths[cellKey(row, column)] ?? 0;
      widths[column] = Math.max(widths[column], width);
    }
  }
  return widths.map((width) => width || MIN_COLUMN_WIDTH);
}

export function totalWidth(widths: number[]) {
  return widths.reduce((sum, width) => sum + width, 0);
}

/**
 * Widths for a table in `available` points. One that fits is spread to fill
 * it. One that doesn't keeps its narrow columns whole and shares what is left
 * between the wide ones, which wrap; it only runs past the edge when even
 * that would squeeze a column under `MIN_COLUMN_WIDTH`.
 */
export function fitColumns(natural: number[], available: number): number[] {
  if (totalWidth(natural) <= available) return spreadColumns(natural, available);
  const widths = [...natural];
  const narrowestFirst = natural
    .map((_, column) => column)
    .sort((a, b) => natural[a] - natural[b]);
  let remaining = available;
  narrowestFirst.forEach((column, index) => {
    const share = remaining / (natural.length - index);
    const width = Math.floor(Math.min(natural[column], Math.max(share, MIN_COLUMN_WIDTH)));
    widths[column] = width;
    remaining -= width;
  });
  return widths;
}

/** Full screen there is room to scroll both ways, so nothing is squeezed. */
export function sheetColumns(natural: number[], available: number): number[] {
  if (totalWidth(natural) <= available) return spreadColumns(natural, available);
  return natural;
}

function spreadColumns(natural: number[], available: number) {
  const extra = (available - totalWidth(natural)) / natural.length;
  return natural.map((width) => Math.floor(width + extra));
}

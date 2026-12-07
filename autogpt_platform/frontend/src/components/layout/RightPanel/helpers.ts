// Marks the panel element, so the resize handle inside it can find and
// measure it.
export const RIGHT_PANEL_ATTRIBUTE = "data-right-panel";

// Space kept for everything else in the row (the main column and the left
// rail) when a panel is dragged wider or fitted to its row.
export const RIGHT_PANEL_RESERVED_WIDTH = 440;

// The width to render: the asked-for width, or the space the row leaves when
// that is less. A non-positive reading (jsdom reports 0) counts as unknown.
export function fitWidth(width: number, availableWidth: number | null) {
  if (availableWidth == null || availableWidth <= 0) return width;
  return Math.min(width, availableWidth);
}

// Pixels one arrow-key press moves the panel's edge.
export const RIGHT_PANEL_KEYBOARD_STEP = 16;

interface WidthLimits {
  minWidth: number;
  maxWidth: number | undefined;
  /** The width of the row the panel sits in. */
  rowWidth: number;
  reservedWidth: number;
}

// The nearest width the panel may take: no narrower than its minimum, and no
// wider than its maximum or the space the rest of the row leaves.
export function clampPanelWidth(width: number, limits: WidthLimits) {
  const available = limits.rowWidth - limits.reservedWidth;
  const cappedMax = limits.maxWidth
    ? Math.min(limits.maxWidth, available)
    : available;
  const effectiveMax = Math.max(limits.minWidth, cappedMax);
  return Math.min(effectiveMax, Math.max(limits.minWidth, width));
}

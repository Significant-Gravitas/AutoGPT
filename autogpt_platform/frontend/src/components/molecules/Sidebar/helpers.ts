export interface SidebarResizeLimits {
  rail: number;
  min: number;
  labels: number;
  max: number;
  base: number;
}

const FALLBACK_ROOT_FONT_SIZE = 16;

function rootFontSize() {
  const size = parseFloat(getComputedStyle(document.documentElement).fontSize);
  return Number.isFinite(size) && size > 0 ? size : FALLBACK_ROOT_FONT_SIZE;
}

// A length variable, in pixels. Undefined when it is unset or not a plain
// rem or px length.
export function readLength(element: HTMLElement, name: string) {
  const raw = (
    getComputedStyle(element).getPropertyValue(name) ||
    element.style.getPropertyValue(name)
  ).trim();
  const amount = parseFloat(raw);
  if (!Number.isFinite(amount)) return undefined;
  if (raw.endsWith("rem")) return amount * rootFontSize();
  if (raw.endsWith("px")) return amount;
  return undefined;
}

export function readResizeLimits(
  element: HTMLElement,
): SidebarResizeLimits | undefined {
  const rail = readLength(element, "--shell-sidebar-width-collapsed");
  const min = readLength(element, "--shell-sidebar-width-min");
  const labels = readLength(element, "--shell-sidebar-width-labels");
  const max = readLength(element, "--shell-sidebar-width-max");
  if (
    rail === undefined ||
    min === undefined ||
    labels === undefined ||
    max === undefined
  ) {
    return undefined;
  }
  const base = readLength(element, "--sidebar-width") ?? max;
  return { rail, min, labels, max, base: clamp(base, min, max) };
}

export function clamp(value: number, low: number, high: number) {
  return Math.min(Math.max(value, low), high);
}

// 1 at the width where labels start to fade, 0 at the width that settles to
// the rail.
export function getLabelOpacity(width: number, limits: SidebarResizeLimits) {
  if (limits.labels <= limits.min) return width < limits.min ? 0 : 1;
  const opacity = (width - limits.min) / (limits.labels - limits.min);
  return Math.round(clamp(opacity, 0, 1) * 100) / 100;
}

export function getSidebarWidthStyle(width: number) {
  return `clamp(var(--shell-sidebar-width-min), ${width}px, var(--shell-sidebar-width-max))`;
}

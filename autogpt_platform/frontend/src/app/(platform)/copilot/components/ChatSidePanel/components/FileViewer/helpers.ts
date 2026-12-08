/** How far one press of plus or minus goes. */
const ZOOM_STEP = 1.25;
const MIN_ZOOM = 0.1;
const MAX_ZOOM = 8;

export interface ImageMetrics {
  naturalWidth: number;
  naturalHeight: number;
  /** The scale at which the whole image fits its stage, never above 1. */
  fitScale: number;
}

export function stepZoom(scale: number, direction: "in" | "out") {
  const next = direction === "in" ? scale * ZOOM_STEP : scale / ZOOM_STEP;
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, next));
}

export function fitScaleFor(
  naturalWidth: number,
  naturalHeight: number,
  stageWidth: number,
  stageHeight: number,
) {
  if (!naturalWidth || !naturalHeight || !stageWidth || !stageHeight) return 1;
  return Math.min(1, stageWidth / naturalWidth, stageHeight / naturalHeight);
}

/** "report.final.PDF" gives "pdf"; a name with no extension gives "". */
export function extensionOf(fileName: string) {
  const dot = fileName.lastIndexOf(".");
  return dot > 0 ? fileName.slice(dot + 1).toLowerCase() : "";
}

export function formatBytes(bytes?: number) {
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

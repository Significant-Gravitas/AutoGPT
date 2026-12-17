/** The tool Otto calls to answer with cards (backend `render_ui`). */
export const RENDER_UI_TOOL = "render_ui";

export type BlockTone = "neutral" | "positive" | "negative" | "warning";
export type BlockStatus = "ok" | "warning" | "error" | "idle";

// The backend's `render_ui_models.py`, which validates every block it stores.
export interface StatsBlock {
  type: "stats";
  items: { label: string; value: string; change?: string | null; tone?: BlockTone | null }[];
}

export interface ChartBlock {
  type: "chart";
  title?: string | null;
  kind: "line" | "area" | "bar";
  x_labels: string[];
  series: { name: string; values: number[] }[];
  unit?: string | null;
  annotation?: { x: string; label: string } | null;
}

export interface WorkflowDiagramBlock {
  type: "workflow_diagram";
  title?: string | null;
  steps: { label: string; detail?: string | null; status?: BlockStatus | null }[];
}

export interface GalleryBlock {
  type: "gallery";
  title?: string | null;
  images: { src: string; caption: string }[];
}

export interface TimelineBlock {
  type: "timeline";
  title?: string | null;
  items: {
    date?: string | null;
    title: string;
    detail?: string | null;
    status?: BlockStatus | null;
  }[];
}

export interface OptionsBlock {
  type: "options";
  items: { title: string; description?: string | null; tone?: BlockTone | null }[];
}

export interface TableBlock {
  type: "table";
  title?: string | null;
  columns: string[];
  rows: string[][];
}

export type UIBlock =
  | StatsBlock
  | ChartBlock
  | WorkflowDiagramBlock
  | GalleryBlock
  | TimelineBlock
  | OptionsBlock
  | TableBlock;

type Checked = Record<string, unknown>;

function isObject(value: unknown): value is Checked {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function isObjectList(value: unknown): value is Checked[] {
  return Array.isArray(value) && value.every(isObject);
}

// What each block's view reads as a list, so a malformed stored block is
// skipped instead of breaking the cards next to it. A type missing here is
// one this app is too old to know, and it is skipped too.
const BLOCK_CHECKS: Record<string, (block: Checked) => boolean> = {
  stats: (block) => isObjectList(block.items),
  chart: (block) =>
    Array.isArray(block.x_labels) &&
    isObjectList(block.series) &&
    block.series.every(
      (series) =>
        Array.isArray(series.values) &&
        series.values.length === (block.x_labels as unknown[]).length &&
        series.values.every((value) => typeof value === "number" && Number.isFinite(value)),
    ),
  workflow_diagram: (block) => isObjectList(block.steps),
  gallery: (block) => isObjectList(block.images),
  timeline: (block) => isObjectList(block.items),
  options: (block) => isObjectList(block.items),
  table: (block) =>
    Array.isArray(block.columns) &&
    Array.isArray(block.rows) &&
    block.rows.every(Array.isArray),
};

function toRecord(value: unknown): Checked | null {
  if (typeof value === "string") {
    try {
      return toRecord(JSON.parse(value) as unknown);
    } catch {
      return null;
    }
  }
  return isObject(value) ? value : null;
}

function isRenderable(value: unknown): value is UIBlock {
  if (!isObject(value)) return false;
  const check = BLOCK_CHECKS[String(value.type)];
  return Boolean(check) && check(value);
}

/** The cards a `render_ui` result carries, or null for a refusal or nothing to show. */
export function parseUIBlocks(output: unknown): UIBlock[] | null {
  const record = toRecord(output);
  if (!record || record.type !== "ui_blocks" || !Array.isArray(record.blocks)) return null;
  const blocks = record.blocks.filter(isRenderable);
  return blocks.length > 0 ? blocks : null;
}

/** What a screen reader hears for a chart: each point with its label. */
export function getChartSummary(block: ChartBlock) {
  const unit = block.unit ? ` ${block.unit}` : "";
  const lines = block.series.map((series) => {
    const points = block.x_labels.map(
      (label, index) => `${label}: ${series.values[index]}${unit}`,
    );
    return `${series.name}, ${points.join(", ")}`;
  });
  const note = block.annotation
    ? [`Note at ${block.annotation.x}: ${block.annotation.label}`]
    : [];
  return [block.title ?? "Chart", ...lines, ...note].join(". ");
}

// A number, money or a percentage, optionally signed: "1,240", "$3.5k", "-12%".
const NUMERIC_CELL = /^[-+]?[$€£]?\d[\d,.]*\s?(%|[kKmMbB])?$/;

/** Columns whose every cell is a number, so they line up on the right. */
export function getNumericColumns(block: TableBlock) {
  return block.columns.map((_column, index) =>
    block.rows.every((row) => NUMERIC_CELL.test((row[index] ?? "").trim())),
  );
}

const MAX_TICKS = 12;

/** Round steps for a chart's value axis that cover every value and zero. */
export function chartTicks(values: number[], count = 4) {
  const low = Math.min(0, ...values);
  const high = Math.max(0, ...values);
  if (low === high) return [0, 1];
  const rough = (high - low) / count;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const step =
    [1, 2, 2.5, 5, 10].map((factor) => factor * magnitude).find((size) => size >= rough) ??
    10 * magnitude;
  const start = Math.floor(low / step) * step;
  const end = Math.ceil(high / step) * step;
  const steps = Math.round((end - start) / step);
  // Values near the edge of what a number can hold overflow the rounded
  // bounds; an axis from the lowest to the highest value still draws them.
  if (![step, start, end].every(Number.isFinite) || steps < 1 || steps > MAX_TICKS) {
    return [low, high];
  }
  // Floating point drifts on steps like 0.1; keep the labels clean.
  return Array.from({ length: steps + 1 }, (_tick, index) =>
    Number((start + index * step).toPrecision(12)),
  );
}

/**
 * A short axis label: 1200 as "1.2k", 3000000 as "3M". With the axis's step,
 * small values keep enough decimals to tell neighbouring ticks apart.
 */
export function formatTick(value: number, step?: number) {
  const size = Math.abs(value);
  if (size >= 1e9) return `${trim(value / 1e9, step && step / 1e9)}B`;
  if (size >= 1e6) return `${trim(value / 1e6, step && step / 1e6)}M`;
  if (size >= 1e3) return `${trim(value / 1e3, step && step / 1e3)}k`;
  return trim(value, step);
}

function trim(value: number, step?: number) {
  return String(Number(value.toFixed(decimalsFor(step))));
}

function decimalsFor(step?: number) {
  if (!step || !Number.isFinite(step) || Math.abs(step) >= 1) return 2;
  const [, fraction = ""] = String(Number(step.toPrecision(6))).split(".");
  const exponent = /e-(\d+)$/.exec(String(step));
  const needed = exponent ? Number(exponent[1]) + 1 : fraction.length;
  return Math.min(20, Math.max(2, needed));
}

/** A unit of up to three characters follows each tick; a longer one sits above the chart. */
export function chartUnit(unit: string | null | undefined) {
  if (!unit) return { tickSuffix: "", caption: null };
  return unit.length <= 3 ? { tickSuffix: unit, caption: null } : { tickSuffix: "", caption: unit };
}

/** Which x labels fit under a chart this wide, evenly spread. */
export function visibleLabelIndexes(count: number, width: number, minGap = 56) {
  const fits = Math.max(1, Math.floor(width / minGap));
  const step = Math.ceil(count / fits);
  return Array.from({ length: count }, (_label, index) => index).filter(
    (index) => index % step === 0,
  );
}

/** The y of a value on a chart whose axis runs from the first tick to the last. */
export function chartY(value: number, ticks: number[], top: number, height: number) {
  const low = ticks[0];
  const high = ticks[ticks.length - 1];
  return top + height * (1 - (value - low) / (high - low));
}

/** The x of the point at `index`: bars sit mid-slot, lines run edge to edge. */
export function chartX(args: { index: number; count: number; left: number; width: number; isBar: boolean }) {
  const { index, count, left, width, isBar } = args;
  if (isBar) return left + ((index + 0.5) * width) / count;
  if (count === 1) return left + width / 2;
  return left + (index * width) / (count - 1);
}

import type { Colors } from "@/lib/theme";

import type { BlockStatus, BlockTone } from "./helpers";

export function toneText(tone: BlockTone, colors: Colors) {
  const byTone: Record<BlockTone, string> = {
    neutral: colors.textTertiary,
    positive: colors.success,
    negative: colors.error,
    warning: colors.warning,
  };
  return byTone[tone];
}

export function toneSurface(tone: BlockTone, colors: Colors) {
  const byTone: Record<BlockTone, string> = {
    neutral: colors.surfaceRaised,
    positive: colors.successSurface,
    negative: colors.errorSurface,
    warning: colors.warningSurface,
  };
  return byTone[tone];
}

export function statusDot(status: BlockStatus, colors: Colors) {
  const byStatus: Record<BlockStatus, string> = {
    ok: colors.success,
    warning: colors.warning,
    error: colors.error,
    idle: colors.borderStrong,
  };
  return byStatus[status];
}

// Colour alone doesn't reach everyone, so a step in trouble also says so.
export const STATUS_LABELS: Partial<Record<BlockStatus, string>> = {
  warning: "Needs attention",
  error: "Problem",
};

export function chartSeriesColors(colors: Colors) {
  return [colors.brand, colors.sky, colors.orange];
}

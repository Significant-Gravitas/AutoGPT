import {
  Alert01Icon,
  CancelCircleIcon,
  CheckmarkCircle02Icon,
  ClockIcon,
  Loading03Icon,
  PlayIcon,
  StopCircleIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { Tone } from "@/components/styles/tones";

export interface RunStatusDisplay {
  icon: IconSvgElement;
  tone: Tone;
  spin: boolean;
}

const RUN_STATUS: Record<string, RunStatusDisplay> = {
  COMPLETED: { icon: CheckmarkCircle02Icon, tone: "success", spin: false },
  FAILED: { icon: CancelCircleIcon, tone: "error", spin: false },
  RUNNING: { icon: Loading03Icon, tone: "brand-strong", spin: true },
  QUEUED: { icon: ClockIcon, tone: "warning", spin: false },
  REVIEW: { icon: Alert01Icon, tone: "warning", spin: false },
  TERMINATED: { icon: StopCircleIcon, tone: "subtle", spin: false },
};

const FALLBACK_STATUS: RunStatusDisplay = {
  icon: PlayIcon,
  tone: "subtle",
  spin: false,
};

/** The icon that stands for a run's status: a tick, a cross, a spinner. */
export function getRunStatusDisplay(status: string | null | undefined) {
  return RUN_STATUS[status?.toUpperCase() ?? ""] ?? FALLBACK_STATUS;
}

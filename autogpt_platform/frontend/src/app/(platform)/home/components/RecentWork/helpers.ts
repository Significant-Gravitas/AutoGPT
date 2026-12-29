import {
  Alert02Icon,
  AlertDiamondIcon,
  CheckListIcon,
  File01Icon,
  PlugIcon,
  RepeatIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { HomeBriefingOutcome } from "@/app/api/__generated__/models/homeBriefingOutcome";
import type { HomeBriefingOutcomeStatus } from "@/app/api/__generated__/models/homeBriefingOutcomeStatus";
import type { HomeRecentWorkGroup } from "@/app/api/__generated__/models/homeRecentWorkGroup";
import type { HomeRecentWorkItemCategory } from "@/app/api/__generated__/models/homeRecentWorkItemCategory";
import type { HomeWorkActorKind } from "@/app/api/__generated__/models/homeWorkActorKind";
import { describeFailedSteps } from "@/lib/run-health";

type OutcomeLook = {
  icon: IconSvgElement;
  markClassName: string;
  noteClassName: string;
  /** Names the mark when the row's own words don't say the status. */
  label?: string;
};

// A failed step doesn't fail its run, so a run can complete with errors. It
// gets the Library's warning mark and says how many steps failed.
const OUTCOME_LOOKS: Record<HomeBriefingOutcomeStatus, OutcomeLook> = {
  completed: {
    icon: CheckListIcon,
    markClassName: "bg-surface-hover text-foreground-tertiary",
    noteClassName: "",
  },
  completed_with_errors: {
    icon: Alert02Icon,
    markClassName: "bg-warning-surface text-warning-foreground",
    noteClassName: "text-warning-foreground",
    label: "Completed with errors",
  },
  failed: {
    icon: AlertDiamondIcon,
    markClassName: "bg-error-surface text-error-hover",
    noteClassName: "text-error-hover",
  },
};

export function getOutcomeLook(status: HomeBriefingOutcomeStatus): OutcomeLook {
  return OUTCOME_LOOKS[status] ?? OUTCOME_LOOKS.completed;
}

/** What the row says about how the run went; a plain completion says nothing. */
export function getOutcomeNote(outcome: HomeBriefingOutcome): string | null {
  if (outcome.status === "failed") return "Failed";
  if (outcome.status !== "completed_with_errors") return null;
  const failedSteps = outcome.failed_step_count ?? 0;
  return failedSteps > 0
    ? describeFailedSteps(failedSteps)
    : "Completed with errors";
}

export function getWorkItemIcon(
  category: HomeRecentWorkItemCategory,
): IconSvgElement {
  if (category === "integration") return PlugIcon;
  if (category === "schedule") return RepeatIcon;
  return File01Icon;
}

// The team did the work on someone's behalf; a workflow ran on its own.
export function splitGroupsBySection(groups: HomeRecentWorkGroup[]) {
  return {
    team: groups.filter((group) => group.actor.kind !== "workflow"),
    workflows: groups.filter((group) => group.actor.kind === "workflow"),
  };
}

export function getRunTriggerLabel(
  trigger: HomeBriefingOutcome["trigger"],
): string {
  if (trigger === "schedule") return "Scheduled run";
  if (trigger === "webhook") return "Triggered run";
  return "Manual run";
}

type ActorChip = { label: string; className: string };

// The chip is the fastest way to tell the two halves of the card apart, so
// each kind gets its own colour and a matching glow.
const ACTOR_CHIPS: Record<HomeWorkActorKind, ActorChip> = {
  expert: {
    label: "Expert",
    className:
      "border-info/30 bg-info-surface text-info-foreground shadow-status-glow shadow-info/70",
  },
  workflow: {
    label: "Workflow",
    className:
      "border-warning-border bg-warning-surface text-yellow-foreground shadow-status-glow shadow-yellow/90",
  },
  autopilot: {
    label: "Otto",
    className: "border-border-base bg-surface text-foreground-tertiary",
  },
};

export function getActorChip(kind: HomeWorkActorKind): ActorChip {
  return ACTOR_CHIPS[kind] ?? ACTOR_CHIPS.autopilot;
}

// The feed spans a week, so the weekday is load-bearing: "Mon 10:45" vs
// three files all labelled "10:45".
export function formatWorkTime(
  value: Date | null | undefined,
  timeZone: string,
  locale?: string,
): string {
  if (!value) return "Recently";
  return new Intl.DateTimeFormat(locale, {
    timeZone,
    weekday: "short",
    hour: "numeric",
    minute: "2-digit",
  }).format(new Date(value));
}

export function formatGroupCounts(group: HomeRecentWorkGroup): string {
  return [
    countLabel(group.run_count ?? 0, "run"),
    countLabel(group.file_count ?? 0, "file"),
    countLabel(group.integration_count ?? 0, "action"),
    countLabel(group.schedule_count ?? 0, "schedule"),
  ]
    .filter(Boolean)
    .join(" · ");
}

function countLabel(count: number, noun: string): string | null {
  if (count === 0) return null;
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

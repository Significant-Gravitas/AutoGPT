import type { TrialStatusResponse } from "@/app/api/__generated__/models/trialStatusResponse";
import { formatTrialEndDate } from "@/components/organisms/TrialCard/helpers";
import { OnboardingStep, UserOnboarding } from "@/lib/autogpt-server-api";

export interface Task {
  id: OnboardingStep;
  name: string;
  amount: number;
  details: string;
  video?: string;
  progress?: {
    current: number;
    target: number;
  };
}

export interface TaskGroup {
  name: string;
  details: string;
  tasks: Task[];
}

export function getTaskGroups(state: UserOnboarding | null): TaskGroup[] {
  return [
    {
      name: "First Wins",
      details: "Kickstart your journey with quick wins.",
      tasks: [
        {
          id: "ONBOARDING_COMPLETE",
          name: "Complete onboarding",
          amount: 3,
          details: "",
        },
        {
          id: "MARKETPLACE_ADD_AGENT",
          name: "Hire an expert or get a workflow from the marketplace",
          amount: 1,
          details:
            "Hire an expert in the Marketplace, or add one of its workflows to your Library",
          video: "/onboarding/marketplace-add.mp4",
        },
        {
          id: "LIBRARY_RUN_AGENT",
          name: "Open the Library page and run a workflow",
          amount: 1,
          details: "Go to the Library, open a workflow you want, and run it",
          video: "/onboarding/agent-run.mp4",
        },
      ],
    },
    {
      name: "Consistency Challenge",
      details: "Build your rhythm and make workflows part of your routine.",
      tasks: [
        {
          id: "SCHEDULE_AGENT",
          name: "Schedule your first workflow",
          amount: 1,
          details: "Schedule a workflow to run on a recurring basis",
          video: "/onboarding/agent-schedule.mp4",
        },
        {
          id: "RUN_3_DAYS",
          name: "Run workflows 3 days in a row",
          amount: 1,
          details:
            "Run any workflows from the Library or Builder for 3 days in a row",
          progress: {
            current: state?.consecutiveRunDays || 0,
            target: 3,
          },
        },
      ],
    },
    {
      name: "The Pro Playground",
      details: "Master powerful features to supercharge your workflow.",
      tasks: [
        {
          id: "TRIGGER_WEBHOOK",
          name: "Trigger a workflow via webhook",
          amount: 1,
          details:
            "In the Builder, go to Settings and copy the Webhook URL. Use it to trigger your workflow from another app.",
        },
        {
          id: "RUN_14_DAYS",
          name: "Run workflows 14 days in a row",
          amount: 1,
          details:
            "Run any workflows from the Library or Builder for 14 days in a row",
          progress: {
            current: state?.consecutiveRunDays || 0,
            target: 14,
          },
        },
        {
          id: "RUN_AGENTS_100",
          name: "Complete 100 workflow runs",
          amount: 1,
          details: "Let your workflows run and complete 100 tasks in total",
          progress: {
            current: state?.agentRuns || 0,
            target: 100,
          },
        },
      ],
    },
  ];
}

export interface EarnRow {
  key: string;
  label: string;
  done: boolean;
  /** Completed, but the credit is owed: the address is not verified yet. */
  held: boolean;
  amount: number;
}

export interface EarnGroup {
  key: string;
  label: string;
  done: boolean;
  /** Sum of the rewards still claimable in this group (0 when done). */
  amount: number;
  /** Done groups start collapsed; in-progress groups start expanded. */
  defaultOpen: boolean;
  rows: EarnRow[];
}

/**
 * Shapes the task groups for the compact panel accordion: every group gets a
 * "Name · N of M" header row, keeps its tasks as sub-rows, and starts
 * collapsed only once fully completed.
 */
export function getEarnGroups(
  groups: TaskGroup[],
  // The onboarding payload is typed as always carrying `completedSteps`, but
  // the rest of the wallet already guards against it being absent — do the same
  // here so a thin backend response degrades to "nothing claimed" and not a
  // TypeError. Plain string[] (not OnboardingStep[]): stored rows may contain
  // legacy step names; the typed task ids still get typo protection.
  completedSteps: string[] | undefined,
  // Steps whose credit the backend is holding. `done` still comes from
  // `completedSteps`, so a row that was never paid keeps its tick.
  heldRewards: string[] | undefined,
): EarnGroup[] {
  const claimed = completedSteps ?? [];
  const held = heldRewards ?? [];

  return groups.map((group): EarnGroup => {
    const rows = group.tasks.map((task) => ({
      key: task.id,
      label: task.name,
      done: claimed.includes(task.id),
      held: held.includes(task.id),
      amount: task.amount,
    }));
    const completedCount = rows.filter((row) => row.done).length;
    // A group with a held row is not done: its credit has not arrived, and the
    // group would otherwise collapse with a "Done" pill over unpaid tasks.
    const done =
      completedCount === rows.length && !rows.some((row) => row.held);

    return {
      key: group.name,
      label: `${group.name} · ${completedCount} of ${rows.length}`,
      done,
      amount: rows
        .filter((row) => !row.done || row.held)
        .reduce((total, row) => total + row.amount, 0),
      defaultOpen: !done,
      rows,
    };
  });
}

// One line during an active trial; the explainer dialog covers what the card
// pays for. A canceled trial has no plan to start, so it names the end instead.
export function getTrialPlanLine(trial: TrialStatusResponse | undefined) {
  if (!trial?.active) return null;
  const date = trial.ends_at ? formatTrialEndDate(trial.ends_at) : null;
  if (trial.cancel_at_period_end) {
    return date ? `Your trial ends ${date}` : null;
  }
  return date
    ? `Your plan starts ${date}`
    : "Your plan starts when your trial ends";
}

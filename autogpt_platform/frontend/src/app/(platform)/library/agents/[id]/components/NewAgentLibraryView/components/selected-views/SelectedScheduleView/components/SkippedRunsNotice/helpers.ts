import type { EndedShare } from "@/app/api/__generated__/models/endedShare";
import type { SkippedRunsViewProblem } from "@/app/api/__generated__/models/skippedRunsViewProblem";

interface SkippedRunsCopy {
  reason: string;
  fix: string;
}

// Edit Schedule picks a schedule's keys (#17543), so a key problem is fixed
// there; a schedule's inputs can't be changed here, so for those the fix is a
// new schedule. The alert email says the same in the backend's _SKIP_REASONS,
// _SKIP_FIXES and _EXPERT_KEY_FIXES (notifications/alert_causes.py): change
// them together.
const SKIPPED_RUNS_COPY: Record<
  Exclude<SkippedRunsViewProblem, EndedShare["problem"]>,
  SkippedRunsCopy
> = {
  key_removed: {
    reason: "The key it used was removed.",
    fix: "Edit the schedule and choose another key.",
  },
  key_unusable: {
    reason: "It can’t use one of its keys.",
    fix: "Edit the schedule and choose a key that works.",
  },
  inputs_invalid: {
    reason: "Its inputs no longer pass the workflow’s checks.",
    fix: "Schedule the workflow again with inputs that do, then delete this schedule.",
  },
  step_disabled: {
    reason: "One of its steps is switched off.",
    fix: "It runs again once its switched-off steps are back on. To run it sooner, replace them and make a new schedule, then delete this one.",
  },
};

// The alert email says the same (`_share_ended` and `_ended_share_fix` there).
function endedShareCopy(ended: EndedShare): SkippedRunsCopy {
  const who = ended.from_team
    ? `a team admin of ${ended.from_team}`
    : ended.from_person || "whoever shares it";
  return {
    reason:
      ended.problem === "only_to_view"
        ? `${ended.team} can only view this workflow now.`
        : `This workflow is no longer shared with ${ended.team}.`,
    fix: `The schedule is kept and skips each run until ${ended.team} can run it again: ask ${who}, or delete the schedule.`,
  };
}

// Edit Schedule offers no keys on a schedule that runs for an expert, so its
// key problems are fixed with a new schedule.
const EXPERT_KEY_FIXES: Partial<Record<SkippedRunsViewProblem, string>> = {
  key_removed:
    "Schedule the workflow again with another key, then delete this schedule.",
  key_unusable:
    "Schedule the workflow again with a key that works, then delete this schedule.",
};

// The backend is deployed apart from this page, so it can name a problem
// this build has no copy for yet.
const UNNAMED_PROBLEM_COPY: SkippedRunsCopy = {
  reason: "Its runs fail the workflow’s checks.",
  fix: "Schedule the workflow again, then delete this schedule.",
};

interface Args {
  problem: string;
  forExpert: boolean;
  endedShare?: EndedShare | null;
}

export function skippedRunsCopy({
  problem,
  forExpert,
  endedShare,
}: Args): SkippedRunsCopy {
  if (endedShare) return endedShareCopy(endedShare);
  const known: Partial<Record<string, SkippedRunsCopy>> = SKIPPED_RUNS_COPY;
  const expertFixes: Partial<Record<string, string>> = EXPERT_KEY_FIXES;
  const copy = known[problem] ?? UNNAMED_PROBLEM_COPY;
  const expertFix = forExpert ? expertFixes[problem] : undefined;
  return expertFix ? { ...copy, fix: expertFix } : copy;
}

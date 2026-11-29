import type { SkippedRunsViewProblem } from "@/app/api/__generated__/models/skippedRunsViewProblem";

interface SkippedRunsCopy {
  reason: string;
  fix: string;
}

// A schedule's key and inputs can't be changed here until Edit Schedule can
// pick a key (#17543), so the fix offered is a new schedule. The alert email
// says the same in the backend's _SKIP_REASONS and _SKIP_FIXES
// (notifications/alert_causes.py): change both together.
const SKIPPED_RUNS_COPY: Record<SkippedRunsViewProblem, SkippedRunsCopy> = {
  key_removed: {
    reason: "The key it used was removed.",
    fix: "Schedule the workflow again with another key, then delete this schedule.",
  },
  key_unusable: {
    reason: "It can’t use one of its keys.",
    fix: "Schedule the workflow again with a key that works, then delete this schedule.",
  },
  inputs_invalid: {
    reason: "Its inputs no longer pass the workflow’s checks.",
    fix: "Schedule the workflow again with inputs that do, then delete this schedule.",
  },
  step_disabled: {
    reason: "One of its steps is switched off.",
    fix: "It runs again once its workflow passes its checks. To run it sooner, replace the step and schedule the workflow again. Then delete this schedule, or both will run once it passes.",
  },
};

// The backend is deployed apart from this page, so it can name a problem
// this build has no copy for yet.
const UNNAMED_PROBLEM_COPY: SkippedRunsCopy = {
  reason: "Its runs fail the workflow’s checks.",
  fix: "Schedule the workflow again, then delete this schedule.",
};

export function skippedRunsCopy(problem: string): SkippedRunsCopy {
  const known: Partial<Record<string, SkippedRunsCopy>> = SKIPPED_RUNS_COPY;
  return known[problem] ?? UNNAMED_PROBLEM_COPY;
}

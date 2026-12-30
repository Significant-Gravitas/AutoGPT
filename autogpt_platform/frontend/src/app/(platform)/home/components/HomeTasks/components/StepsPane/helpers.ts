import type { HomeTaskStep } from "../../types";

export const STEP_WINDOW = 8;

export interface StepWindow {
  doneBefore: number;
  steps: HomeTaskStep[];
  after: number;
  doneCount: number;
}

/** Long lists show the step that matters (the one that stopped, the one in
 *  progress, else the next to do) with a few around it; the rest are counts. */
export function getStepWindow(steps: HomeTaskStep[]): StepWindow {
  const doneCount = steps.filter((step) => step.state === "done").length;
  if (steps.length <= STEP_WINDOW) {
    return { doneBefore: 0, steps, after: 0, doneCount };
  }
  const focus = Math.max(
    0,
    ["failed", "doing", "todo"]
      .map((state) => steps.findIndex((step) => step.state === state))
      .find((index) => index >= 0) ?? steps.length - 1,
  );
  const start = Math.max(0, Math.min(focus - 2, steps.length - STEP_WINDOW));
  const end = Math.min(steps.length, start + STEP_WINDOW);
  return {
    doneBefore: start,
    steps: steps.slice(start, end),
    after: steps.length - end,
    doneCount,
  };
}

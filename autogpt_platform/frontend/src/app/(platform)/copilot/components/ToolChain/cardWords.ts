import { SUB_WORK_NAME } from "../../tools/GenericTool/subWorkWords";

/** The cards under the chain's rows, with tasks on, name the outcome: a step,
 *  a part of the task. With tasks off every line reads as on dev. */

export function stepCountLabel(count: number, tasksOn: boolean) {
  const noun = tasksOn ? "step" : "block";
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

/** The card's name when its output names no Expert. With tasks on, Otto's
 *  own helper run is a part of the task, waited on or in the background; a
 *  teammate's (delegated or handed off) whose Expert is not known yet is
 *  still an Expert. */
export function subWorkCardName(
  background: boolean,
  tasksOn: boolean,
  teammate = false,
) {
  if (teammate) return "Expert";
  if (tasksOn) return SUB_WORK_NAME;
  return background ? "Background subtask" : "Expert";
}

export function unnamedStepName(tasksOn: boolean) {
  return tasksOn ? "A step" : "Block";
}

export function builtInCategory(tasksOn: boolean) {
  return tasksOn ? "built-in" : "building block";
}

export function openSubWorkLabel(tasksOn: boolean) {
  return tasksOn ? "Open its chat" : "Open sub-session";
}

export function stopSubWorkWords(tasksOn: boolean) {
  return tasksOn
    ? {
        failed: "Could not stop this part of the task",
        label: "Stop this part of the task",
      }
    : { failed: "Could not stop subtask", label: "Stop background subtask" };
}

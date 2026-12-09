import type { ChainRow } from "./helpers";

/** A settled chain's words while tasks are on, where they differ: a to-do
 *  list's items are its task's steps, and a block run is a step. */
export const TASKS_ON_SUMMARY: Partial<Record<ChainRow["category"], string>> = {
  todo: "updated the steps",
  block: "ran steps",
};

/** With tasks on, a to-do list's items are its task's steps, so its row
 *  says "Updated the steps", never "tasks". With tasks off it is as it was. */
export function inStepsWords(row: ChainRow, tasksOn: boolean): ChainRow {
  if (!tasksOn || row.category !== "todo") return row;
  return { ...row, text: row.text.replace(/\btasks\b/, "the steps") };
}

/** With tasks on, a to-do list's row says what happened and opens nothing:
 *  the task card is the chat's one place its steps show. */
export function hasNoStepsBody(row: ChainRow, tasksOn: boolean) {
  return tasksOn && row.tool === "TodoWrite";
}

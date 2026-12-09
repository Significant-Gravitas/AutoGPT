import type { ChainRow } from "./helpers";

/** The chain heading's words for a to-do list while tasks are on. */
export const STEPS_SUMMARY = "updated the steps";

/** With tasks on, a to-do list's items are its task's steps, so its row
 *  says "Updated the steps", never "tasks". With tasks off it is as it was. */
export function inStepsWords(row: ChainRow, tasksOn: boolean): ChainRow {
  if (!tasksOn || row.category !== "todo") return row;
  return { ...row, text: row.text.replace(/\btasks\b/, "the steps") };
}

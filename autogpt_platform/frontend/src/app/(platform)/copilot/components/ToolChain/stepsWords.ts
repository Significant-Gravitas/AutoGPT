import type { ChainRow } from "./helpers";

/** A settled chain's words while tasks are on, where they differ: a to-do
 *  list's items are its task's steps, and a block run is a step. */
const TASKS_ON_SUMMARY: Partial<Record<ChainRow["category"], string>> = {
  todo: "updated the steps",
  block: "ran steps",
};

/** A settled chain's words for a tool whose category says something else,
 *  while tasks are on: a next step offered changes no one on the team. */
const TASKS_ON_TOOL_SUMMARY: Partial<Record<string, string>> = {
  offer_next_step: "offered a next step",
};

/** The words a settled chain uses for `row`, with tasks on where they
 *  differ, else `fallback`. */
export function summaryWords(
  row: ChainRow,
  tasksOn: boolean,
  fallback: string,
): string {
  if (!tasksOn) return fallback;
  return (
    (row.tool ? TASKS_ON_TOOL_SUMMARY[row.tool] : undefined) ??
    TASKS_ON_SUMMARY[row.category] ??
    fallback
  );
}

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

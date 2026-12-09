/** Where a task's steps have got, as Home, the chat's card and its chip
 *  all say it: the step being worked on, "Step 2 of 5". With every step
 *  done it is the last one. */
export function stepProgress(done: number, total: number) {
  const step = Math.min(Math.max(done, 0) + 1, total);
  return { step, label: `Step ${step} of ${total}` };
}

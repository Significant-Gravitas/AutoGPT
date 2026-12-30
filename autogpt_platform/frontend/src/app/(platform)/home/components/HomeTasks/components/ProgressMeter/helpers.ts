/** How far a task's steps have got, in the words the chat's card and its
 *  chip use for the same task: the steps done, "2 of 5 done". The bar
 *  fills to the same count. */
export function stepProgress(done: number, total: number) {
  const count = Math.min(Math.max(done, 0), total);
  return { count, label: `${count} of ${total} done` };
}

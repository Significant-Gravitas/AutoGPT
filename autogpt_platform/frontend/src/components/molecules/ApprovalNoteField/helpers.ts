// The longest note the server takes with an answer: `ReviewItem.message` in
// backend/api/features/graph_executions/review/model.py.
export const MAX_NOTE_LENGTH = 2000;

// The note as the review endpoint takes it: nothing at all when it is blank.
export function noteMessage(note: string | undefined) {
  const message = note?.trim();
  return message ? { message } : {};
}

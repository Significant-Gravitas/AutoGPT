import type { GroupDecision } from "@/components/organisms/PendingReviewsList/PendingReviewsList";

// What the chat says once every review is answered, as it always has.
export function answeredMessage(decidedRuns: string[] | null) {
  return decidedRuns
    ? runsMessage(decidedRuns)
    : `${PROCESSED} ${RESUME} For rejected reviews, no further action is needed.`;
}

interface NotedArgs {
  // Other reviews still wait, so this is not yet the last word.
  left: boolean;
  // Reviews answered before this one, which the chat has not heard of.
  othersAnswered: boolean;
  decidedRuns: string[] | null;
}

// An answer with a note, as the person's own message: the note comes first,
// then only what Otto or the Expert must still do.
export function notedMessage(
  { approved, title, note }: GroupDecision,
  { left, othersAnswered, decidedRuns }: NotedArgs,
) {
  const answer = approved ? "Approved" : "Rejected";
  const said =
    left || othersAnswered
      ? `${answer} “${title}”: ${note}`
      : `${answer}: ${note}`;
  if (decidedRuns)
    return left ? said : `${said}\n\n${runsMessage(decidedRuns)}`;
  if (left) return approved ? `${said}\n\n${RESUME}` : said;
  // The note says what to do about a rejection; nothing else is left to run.
  return approved || othersAnswered
    ? `${said}\n\n${PROCESSED} ${RESUME}`
    : said;
}

const PROCESSED = "All pending reviews have been processed.";
const RESUME =
  "For any approved reviews, call resume_capability with the corresponding review_id to execute them.";

// Graph executions auto-resume after approval; chat reviews need resume_capability.
function runsMessage(decidedRuns: string[]) {
  const many = decidedRuns.length > 1;
  return (
    `${PROCESSED} ` +
    `The workflow execution${many ? "s" : ""} will resume automatically for approved reviews. ` +
    `Use view_agent_output with ${decidedRuns.map((id) => `execution_id="${id}"`).join(", ")} to check the result${many ? "s" : ""}.`
  );
}

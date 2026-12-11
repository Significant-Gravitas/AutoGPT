import type { GroupDecision } from "@/components/organisms/PendingReviewsList/PendingReviewsList";

// The message the chat sends once every review is answered. Notes open it, as
// the person's own words; with none it reads as it always has.
export function reviewsMessage(
  decisions: GroupDecision[],
  decidedRuns: string[] | null,
) {
  const notes = decisions.filter((d) => d.note);
  const said = notes
    .map(({ approved, title, note }) => {
      const answer = approved ? "Approved" : "Rejected";
      return decisions.length > 1
        ? `${answer} “${title}”: ${note}`
        : `${answer}: ${note}`;
    })
    .join("\n");
  // Nothing to run or check: the rejections and their notes say it all.
  if (said && !decidedRuns && decisions.every((d) => !d.approved && d.note))
    return said;
  const next = decidedRuns
    ? runsMessage(decidedRuns)
    : "All pending reviews have been processed. " +
      "For any approved reviews, call resume_capability with the corresponding review_id to execute them." +
      // A note says what to do about a rejection.
      (said ? "" : " For rejected reviews, no further action is needed.");
  return said ? `${said}\n\n${next}` : next;
}

// Graph executions auto-resume after approval; chat reviews need resume_capability.
function runsMessage(decidedRuns: string[]) {
  const many = decidedRuns.length > 1;
  return (
    `All pending reviews have been processed. ` +
    `The workflow execution${many ? "s" : ""} will resume automatically for approved reviews. ` +
    `Use view_agent_output with ${decidedRuns.map((id) => `execution_id="${id}"`).join(", ")} to check the result${many ? "s" : ""}.`
  );
}

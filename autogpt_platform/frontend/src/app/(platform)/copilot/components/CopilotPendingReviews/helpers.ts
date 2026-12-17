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
  decidedRuns: string[] | null;
}

// An answer with a note, as the person's own message. After it, for Otto or
// the Expert alone: which review it answers and what is left to do.
export function notedMessage(
  { approved, title, note }: GroupDecision,
  { left, decidedRuns }: NotedArgs,
) {
  const said = `${approved ? "Approved" : "Rejected"}: ${note}`;
  const next = nextStep(approved, left, decidedRuns);
  return `${said}${ANSWERS}${shortTitle(title)}”.${next && ` ${next}`}`;
}

function nextStep(
  approved: boolean,
  left: boolean,
  decidedRuns: string[] | null,
) {
  if (left) return approved && !decidedRuns ? RESUME : "";
  if (decidedRuns) return runsMessage(decidedRuns);
  // A review approved earlier, here or in another tab, may still have to run.
  return `${PROCESSED} ${RESUME}`;
}

// The part of a noted answer the person wrote, which is all their bubble shows.
export function personsWords(text: string) {
  if (!/^(Approved|Rejected): /.test(text)) return text;
  const end = text.lastIndexOf(ANSWERS);
  return end === -1 ? text : text.slice(0, end);
}

const ANSWERS = "\n\nThis answers the review “";
const PROCESSED = "All pending reviews have been processed.";
const RESUME =
  "For any approved reviews, call resume_capability with the corresponding review_id to execute them.";
const TITLE_CHARS = 80;

// The title can be another service's words, such as an MCP tool's name, so
// the message quotes one short line of it.
function shortTitle(title: string) {
  const line = title.split(/\s+/).join(" ").trim();
  return line.length > TITLE_CHARS
    ? `${line.slice(0, TITLE_CHARS - 1).trimEnd()}…`
    : line;
}

// Graph executions auto-resume after approval; chat reviews need resume_capability.
function runsMessage(decidedRuns: string[]) {
  const many = decidedRuns.length > 1;
  return (
    `${PROCESSED} ` +
    `The workflow execution${many ? "s" : ""} will resume automatically for approved reviews. ` +
    `Use view_agent_output with ${decidedRuns.map((id) => `execution_id="${id}"`).join(", ")} to check the result${many ? "s" : ""}.`
  );
}

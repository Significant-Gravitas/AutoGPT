import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import { continueText } from "@/app/(platform)/copilot/components/ChatTasks/continueTask";
import { continueFailure } from "@/app/(platform)/copilot/continueFailure";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

export const ANSWER_FAILED = "Your answer didn't go through. Try again.";

export function statusOf(error: unknown) {
  return error instanceof ApiError ? error.status : null;
}

function detailOf(error: unknown) {
  if (!(error instanceof ApiError)) return null;
  const detail = (error.response as { detail?: unknown } | null)?.detail;
  return typeof detail === "string" ? detail : null;
}

/** The review endpoint's answers to parts already answered: 404 or 409
 *  for parts gone, and 400 for parts answered the other way (the backend
 *  raises "already processed with status APPROVED, cannot change to
 *  REJECTED" as a ValueError, which it serves as 400). Each one reads the
 *  feed again to tell what happened. */
export function isReviewConflict(error: unknown) {
  const status = statusOf(error);
  return status === 400 || status === 404 || status === 409;
}

const STEP_ANSWERED = "This step was already answered.";
const STEP_GONE = "This task offered no next step.";
const EXPERT_GONE = "That Expert is no longer on the team.";

/** Only "already answered" means the step was answered somewhere else;
 *  every other refusal leaves the card, saying why it can't start. */
export function nextStepFailure(error: unknown, name: string) {
  const status = statusOf(error);
  const detail = detailOf(error);
  if (status === 409 && detail === STEP_ANSWERED) {
    return { answered: true, message: ANSWER_FAILED };
  }
  if (status === 409 && detail === EXPERT_GONE) {
    return {
      answered: false,
      message: `${name} is no longer on your team, so this can't start. Open the chat to carry on.`,
    };
  }
  if (status === 409 && detail === STEP_GONE) {
    return {
      answered: false,
      message:
        "This next step isn't on offer anymore. Open the chat to carry on.",
    };
  }
  return { answered: false, message: ANSWER_FAILED };
}

/** A conflict that left the card in the feed: some of its parts were
 *  answered elsewhere (what is left stays to answer), or none were and the
 *  answer could not land yet. */
export function partsAnsweredElsewhere(
  before: HomeTaskCard,
  after: HomeTaskCard,
) {
  const was = before.approvals?.length ?? 0;
  const now = after.approvals?.length ?? 0;
  if (now < was) {
    return "Some of these were answered elsewhere. The rest are here to answer.";
  }
  return "This can't be answered right now. Try again in a moment.";
}

const QUESTION_ANSWERED = "This question was already answered.";
const QUESTION_IN_CHAT = "This question is answered in the chat.";

/** What a pick that did not go says. The question answered or asked again
 *  in the chat, or its task gone, means it was answered elsewhere. A pick
 *  whose turn could not start (no plan, the allowance spent, or too many
 *  tasks running at once) says why as "try again" does: the chat refuses
 *  a turn the same way on both routes. */
export function questionFailure(error: unknown, name: string) {
  const status = statusOf(error);
  const detail = detailOf(error);
  if (status === 404 || (status === 409 && detail === QUESTION_ANSWERED)) {
    return { answered: true, message: ANSWER_FAILED };
  }
  if (status === 409 && detail === QUESTION_IN_CHAT) {
    return { answered: false, message: "This one is answered in the chat." };
  }
  if (status === 409 && detail === "unsupported_connection") {
    return {
      answered: false,
      message: "This chat can't take an answer from here. Open it to answer.",
    };
  }
  if (status === 402 || status === 429) {
    const refused = continueFailure(error);
    if (refused.kind !== "failed") {
      return { answered: false, message: continueText(refused, name, "home") };
    }
  }
  return { answered: false, message: ANSWER_FAILED };
}

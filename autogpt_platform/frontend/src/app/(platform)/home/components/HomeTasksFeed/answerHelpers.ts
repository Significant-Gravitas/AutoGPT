import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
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

/** What a failed "try again" says, and whether the chat is in fact already
 *  working (a turn was running), which counts as on its way. */
export function retryFailure(error: unknown, name: string) {
  const status = statusOf(error);
  const detail = detailOf(error);
  if (status === 409 && detail === "turn_in_progress") {
    return { busy: true, message: `${name} is already working on it.` };
  }
  if (status === 409) {
    return {
      busy: false,
      message: "This chat can't pick up from here. Open it to carry on.",
    };
  }
  if (status === 402 || status === 429) {
    return {
      busy: false,
      message:
        "You've reached a usage limit. Open the chat to see when it resets.",
    };
  }
  return {
    busy: false,
    message: `${name} couldn't start again. Open the chat to see why.`,
  };
}

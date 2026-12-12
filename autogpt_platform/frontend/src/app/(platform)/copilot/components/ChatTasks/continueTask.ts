import { postV2ContinueSession } from "@/app/api/__generated__/endpoints/chat/chat";
import { continueFailure, type ContinueFailure } from "../../continueFailure";
import type { CopilotLlmModel } from "../../store";

/** What "try again" on a stuck task came to: the chat picked its task back
 *  up, or why it did not (a chat already working counts as on its way). */
export type ContinueOutcome = { kind: "started" } | ContinueFailure;

/** Picks a stuck task back up in its chat through the chat's continue route,
 *  the same way from Home and from the chat: a turn whose message is a
 *  system note, never a message as the person. In the chat it runs on the
 *  composer's model, as a message sent now would; Home has no composer and
 *  leaves it to the server. */
export async function continueTask(
  sessionId: string,
  model?: CopilotLlmModel,
): Promise<ContinueOutcome> {
  try {
    // "Try again" starts from the step that did not work, with its own
    // note in the chat, not Keep going's checkpoint.
    await postV2ContinueSession(sessionId, {
      reason: "try_again",
      ...(model ? { model } : {}),
    });
    return { kind: "started" };
  } catch (error) {
    return continueFailure(error);
  }
}

/** What each outcome says, where it is said: Home sends the person to the
 *  chat, which the chat itself cannot. */
export function continueText(
  outcome: ContinueFailure,
  name: string,
  where: "home" | "chat",
) {
  const home = where === "home";
  switch (outcome.kind) {
    case "running":
      return `${name} is already working on it.`;
    case "usage_limit":
      return home
        ? "You've reached a usage limit. Open the chat to see when it resets."
        : "You've reached a usage limit, so this can't start yet.";
    case "plan":
      return "Choose a plan to keep going.";
    case "turn_cap":
      return outcome.message;
    case "unsupported":
      return home
        ? "This chat can't pick up from here. Open it to carry on."
        : "This chat can't pick up from here. Send a message to carry on.";
    default:
      return home
        ? `${name} couldn't start again. Open the chat to see why.`
        : `${name} couldn't start again. Try again in a moment.`;
  }
}

import { postV2ContinueSession } from "@/app/api/__generated__/endpoints/chat/chat";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

/** What "try again" on a stuck task came to: the chat picked its task back
 *  up; it was working already (which counts as on its way); a usage limit
 *  holds it; the chat's connection can't pick up; or it failed. */
export type ContinueOutcome =
  | "started"
  | "busy"
  | "usage_limit"
  | "unsupported"
  | "failed";

/** Picks a stuck task back up in its chat through the chat's continue route,
 *  the same way from Home and from the chat: a turn whose message is a
 *  system note, never a message as the person. */
export async function continueTask(
  sessionId: string,
): Promise<ContinueOutcome> {
  try {
    await postV2ContinueSession(sessionId, null);
    return "started";
  } catch (error) {
    return continueFailure(error);
  }
}

function continueFailure(error: unknown): ContinueOutcome {
  if (!(error instanceof ApiError)) return "failed";
  const detail = (error.response as { detail?: unknown } | null)?.detail;
  if (error.status === 409 && detail === "turn_in_progress") return "busy";
  if (error.status === 409) return "unsupported";
  if (error.status === 402 || error.status === 429) return "usage_limit";
  return "failed";
}

/** What each outcome says, where it is said: Home sends the person to the
 *  chat, which the chat itself cannot. */
export function continueText(
  outcome: Exclude<ContinueOutcome, "started">,
  name: string,
  where: "home" | "chat",
) {
  const home = where === "home";
  switch (outcome) {
    case "busy":
      return `${name} is already working on it.`;
    case "usage_limit":
      return home
        ? "You've reached a usage limit. Open the chat to see when it resets."
        : "You've reached a usage limit, so this can't start yet.";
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

import { useCopilotStreamStore } from "../copilotStreamStore";
import { giveBackRefused } from "./backInComposer";

// No plan (402), another reply holds the chat (409), a usage limit (429).
const REFUSALS = new Set<unknown>([402, 409, 429]);

/** Whether the server refused a message before saving it. Only a send's errors
 *  carry these as `status`, on both sending paths. */
export function isRefusedSend(error: Error) {
  return REFUSALS.has((error as { status?: unknown }).status);
}

/** Keeps the chat's last message, which failed with `error`, for its own box to
 *  take back, words and files, whether or not the chat is open. Returns false when there is none, or only
 *  an expert's kickoff, which is no one's message. */
export function giveBackLastSend(sessionId: string, error: Error) {
  const { getCoord, updateCoord } = useCopilotStreamStore.getState();
  const {
    lastSubmittedMessageText: text,
    lastSubmittedAttachments: attachments,
    lastSubmittedKickoffExpertId: kickoffExpertId,
  } = getCoord(sessionId);
  if (kickoffExpertId || (!text && attachments.length === 0)) return false;
  giveBackRefused(sessionId, { text: text ?? "", attachments }, error);
  updateCoord(sessionId, {
    lastSubmittedMessageText: null,
    lastSubmittedAttachments: [],
  });
  return true;
}

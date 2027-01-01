import { useCopilotStreamStore } from "../copilotStreamStore";
import { returnMessage } from "../returnedMessages";

// No plan (402), another reply holds the chat (409), a usage limit (429).
const REFUSALS = new Set<unknown>([402, 409, 429]);

/** Whether the server refused a message before saving it. Only a send's errors
 *  carry these as `status`, on both sending paths. */
export function isRefusedSend(error: Error) {
  return REFUSALS.has((error as { status?: unknown }).status);
}

/** Gives the chat's last message, which failed with `error`, back to it, words
 *  and files, whether or not the chat is open. Returns false when there is none,
 *  or only an expert's kickoff, which is no one's message. */
export function giveBackLastSend(sessionId: string, error: Error) {
  const { getCoord, updateCoord } = useCopilotStreamStore.getState();
  const {
    lastSubmittedMessageText: text,
    lastSubmittedAttachments: attachments,
    lastSubmittedOrder: order,
    lastSubmittedKickoffExpertId: kickoffExpertId,
  } = getCoord(sessionId);
  if (kickoffExpertId || (!text && attachments.length === 0)) return false;
  returnMessage(sessionId, { text: text ?? "", attachments, order, error });
  updateCoord(sessionId, {
    lastSubmittedMessageText: null,
    lastSubmittedAttachments: [],
  });
  return true;
}

import { readMentionEditor } from "../components/CredentialMention/editorHelpers";
import { useCopilotUIStore, type RefusedMessage } from "../store";

// The message box on screen for each chat, by its element's id.
const boxes = new Map<string, string>();

/** Until the returned call, `inputId` is the box of chat `sessionId`. */
export function showBox(sessionId: string, inputId: string) {
  boxes.set(sessionId, inputId);
  return () => {
    if (boxes.get(sessionId) === inputId) boxes.delete(sessionId);
  };
}

export function holdsWords(inputId: string | undefined) {
  const input = inputId ? document.getElementById(inputId) : null;
  if (!input) return false;
  const words =
    input instanceof HTMLTextAreaElement
      ? input.value
      : readMentionEditor(input);
  return words.trim() !== "";
}

/** Where a message that didn't go out is, as a clause for `toastSendFailure`.
 *  `isAboveWords`: the box held words when the message went back in. */
export function backInComposer(isAboveWords: boolean) {
  return `your message is back in the composer${aboveWords(isAboveWords)}`;
}

/** Hands a message back to its chat's box, and returns whether that holds
 *  words already, which it then goes above. */
export function giveBackToChat(sessionId: string, message: RefusedMessage) {
  const isAboveWords = holdsWords(boxes.get(sessionId));
  useCopilotUIStore.getState().giveBackRefused(sessionId, message);
  return isAboveWords;
}

/** The same for one the server refused with `error`. Returns the sentence that
 *  says where it is, which the chat's error banner shows too. */
export function giveBackRefused(
  sessionId: string,
  message: RefusedMessage,
  error: Error,
) {
  const isAboveWords = giveBackToChat(sessionId, message);
  const sentence = message.text
    ? `It's back in the composer${aboveWords(isAboveWords)}.`
    : "Its files are back in the composer.";
  useCopilotUIStore.getState().noteGivenBack({ error, sentence });
  return sentence;
}

/** `reason` and then `sentence`, whether or not the reason ends with a stop. */
export function thenSay(reason: string | undefined, sentence: string) {
  const said = reason?.trim();
  if (!said) return sentence;
  return `${/[.!?…]$/.test(said) ? said : `${said}.`} ${sentence}`;
}

function aboveWords(isAboveWords: boolean) {
  return isAboveWords ? ", above what you were typing" : "";
}

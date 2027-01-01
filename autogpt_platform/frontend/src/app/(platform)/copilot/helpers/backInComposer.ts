import { readMentionEditor } from "../components/CredentialMention/editorHelpers";
import { useCopilotUIStore, type RefusedMessage } from "../store";
import { MAX_ATTACHMENTS } from "./workspaceAttachments";

interface Box {
  /** Its element's id. */
  inputId: string;
  /** How many more files it can hold. */
  freeSlots: number;
}

// The message box on screen for each chat.
const boxes = new Map<string, Box>();

/** Until the returned call, `box` is the one of chat `sessionId`. */
export function showBox(sessionId: string, box: Box) {
  boxes.set(sessionId, box);
  return () => {
    if (boxes.get(sessionId) === box) boxes.delete(sessionId);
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
  const isAboveWords = holdsWords(boxes.get(sessionId)?.inputId);
  useCopilotUIStore.getState().giveBackRefused(sessionId, message);
  return isAboveWords;
}

/** The same for one the server refused with `error`, whose reason is then
 *  followed by where the message is. */
export function giveBackRefused(
  sessionId: string,
  message: RefusedMessage,
  error: Error,
) {
  const freeSlots = boxes.get(sessionId)?.freeSlots ?? Infinity;
  const isAboveWords = giveBackToChat(sessionId, { ...message, error });
  const count = message.attachments.length;
  const sentence =
    count > freeSlots
      ? `It goes back in the composer once there's room for its ${count === 1 ? "file" : `${count} files`}: a message holds ${MAX_ATTACHMENTS}.`
      : backSentence(message, isAboveWords);
  useCopilotUIStore.getState().noteGivenBack({ error, sentence });
}

/** Says of messages that go back in the box now that they are there. */
export function noteBackInBox(messages: RefusedMessage[], inputId: string) {
  const isAboveWords = holdsWords(inputId);
  for (const message of messages)
    if (message.error)
      useCopilotUIStore.getState().noteGivenBack({
        error: message.error,
        sentence: backSentence(message, isAboveWords),
      });
}

/** The sentence that says where the message refused with `error` is. */
export function whereItIs(error: Error) {
  const { givenBack } = useCopilotUIStore.getState();
  return givenBack?.error === error ? givenBack.sentence : undefined;
}

/** `reason` and then `sentence`, whether or not the reason ends with a stop. */
export function thenSay(reason = "", sentence = "") {
  const said = reason.trim();
  if (!said || !sentence) return said || sentence;
  return `${/[.!?…]$/.test(said) ? said : `${said}.`} ${sentence}`;
}

function aboveWords(isAboveWords: boolean) {
  return isAboveWords ? ", above what you were typing" : "";
}

function backSentence({ text }: RefusedMessage, isAboveWords: boolean) {
  return text
    ? `It's back in the composer${aboveWords(isAboveWords)}.`
    : "Its files are back in the composer.";
}

import { readMentionEditor } from "../components/CredentialMention/editorHelpers";
import { useCopilotUIStore } from "../store";
import type { WorkspaceAttachment } from "./workspaceAttachments";

const ABOVE = ", above what you were typing";

function holdsText(inputId: string) {
  const input = document.getElementById(inputId);
  if (!input) return false;
  const text =
    input instanceof HTMLTextAreaElement
      ? input.value
      : readMentionEditor(input);
  return text.trim() !== "";
}

/** Where a message that didn't go out is, for `toastSendFailure`. Ask before it
 *  is put back. */
export function backInComposer(inputId = "chat-input") {
  return `your message is back in the composer${holdsText(inputId) ? ABOVE : ""}`;
}

/** Hands a message the server refused back to the composer, and returns the
 *  sentence that says so. The chat's error banner shows it with `error`. */
export function giveBackRefused(
  error: Error,
  text: string | null,
  files: WorkspaceAttachment[],
) {
  const sentence = text
    ? `It's back in the composer${holdsText("chat-input") ? ABOVE : ""}.`
    : "Its files are back in the composer.";
  const store = useCopilotUIStore.getState();
  if (text) store.restoreDraft(text);
  if (files.length > 0) store.returnAttachments(files);
  store.noteGivenBack({ error, sentence });
  return sentence;
}

/** `reason` and then `sentence`, whether or not the reason ends with a stop. */
export function thenSay(reason: string | undefined, sentence: string) {
  const said = reason?.trim();
  if (!said) return sentence;
  return `${/[.!?…]$/.test(said) ? said : `${said}.`} ${sentence}`;
}

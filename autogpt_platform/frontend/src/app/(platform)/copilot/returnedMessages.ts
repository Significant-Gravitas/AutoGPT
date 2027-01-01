import { flushSync } from "react-dom";
import { create } from "zustand";
import {
  appendWithinCap,
  MAX_ATTACHMENTS,
  MAX_FOLDER_ATTACHMENTS,
  type Attachment,
} from "./helpers/workspaceAttachments";

/** A message that didn't go out. */
export interface ReturnedMessage {
  text: string;
  attachments: Attachment[];
  /** Of `nextSendOrder`, when it was sent. */
  order: number;
  /** What the server refused it with, whose reason the chat shows. */
  error?: Error;
  /** In the box, `alone` or `above` what was typed since, or waiting for room
   *  there. Unset while no box shows its chat. */
  place?: "alone" | "above" | "needs-files-room" | "needs-folder-room";
}

interface ReturnedMessagesStore {
  /** By chat, in the order they were sent. They stay here, in the box or not,
   *  until they are sent again or taken out. */
  messages: Record<string, ReturnedMessage[]>;
  change: (
    chat: string,
    change: (messages: ReturnedMessage[]) => ReturnedMessage[],
  ) => void;
}

const NONE: ReturnedMessage[] = [];

export const useReturnedMessagesStore = create<ReturnedMessagesStore>(
  (set) => ({
    messages: {},
    change: (chat, change) =>
      set(({ messages }) => {
        const { [chat]: before = NONE, ...others } = messages;
        const after = change(before).filter(
          ({ text, attachments }) => text || attachments.length > 0,
        );
        return {
          messages: after.length > 0 ? { ...others, [chat]: after } : others,
        };
      }),
  }),
);

export function returnedTo(chat: string) {
  return useReturnedMessagesStore.getState().messages[chat] ?? NONE;
}

let sendCount = 0;

/** Grows with every send, so that messages come back in the order of theirs. */
export function nextSendOrder() {
  sendCount += 1;
  return sendCount;
}

type Returning = Omit<ReturnedMessage, "order" | "place"> & {
  order?: number | null;
};

/** Gives a message back to its chat, whose box takes it once it is shown. */
export function returnMessage(chat: string, { order, ...message }: Returning) {
  const returned = { ...message, order: order ?? nextSendOrder() };
  useReturnedMessagesStore
    .getState()
    .change(chat, (messages) =>
      [...messages, returned].toSorted((a, b) => a.order - b.order),
    );
  return returned.order;
}

/** The same outside of a render, and says where the message is then, as a clause
 *  for `toastSendFailure`. */
export function returnAndSay(chat: string, message: Returning) {
  const order = flushSync(() => returnMessage(chat, message));
  const returned = returnedTo(chat).find((held) => held.order === order);
  return whereItIs(returned ?? { ...message, order }, "your message");
}

export function isInBox({ place }: ReturnedMessage) {
  return place === "alone" || place === "above";
}

/** Takes into a box that holds `value` and `others` the messages whose files all
 *  fit, above what was typed since. Returns `messages` itself when none moves. */
export function admit(
  messages: ReturnedMessage[],
  value: string,
  others: Attachment[],
) {
  const shown = messages.filter(isInBox);
  const { typed, stands } = splitWords(shown, value);
  let held = [...shown.flatMap(({ attachments }) => attachments), ...others];
  const placed = messages.map((message) => {
    if (isInBox(message)) return stands ? message : { ...message, text: "" };
    const { next, refused, refusedFolders } = appendWithinCap(
      held,
      message.attachments,
    );
    const place =
      refusedFolders > 0
        ? "needs-folder-room"
        : refused > 0
          ? "needs-files-room"
          : typed.trim()
            ? "above"
            : "alone";
    if (refused === 0 && refusedFolders === 0) held = next;
    return place === message.place ? message : { ...message, place };
  }) satisfies ReturnedMessage[];
  if (placed.every((message, index) => message === messages[index]))
    return { messages, value, typedLength: typed.length };
  const words = joinWords(placed.filter(isInBox));
  const isThereAlready = shown.length === 0 && value === words;
  return {
    messages: placed,
    value:
      !words || isThereAlready
        ? value
        : typed.trim()
          ? `${words}\n\n${typed}`
          : words,
    typedLength: typed.length,
  };
}

/** Takes them out again, as the box turns to another chat. Words changed there
 *  are the person's own and stay. */
export function takeOut(messages: ReturnedMessage[], value: string) {
  const { typed, stands } = splitWords(messages.filter(isInBox), value);
  return {
    messages: messages.map((message) =>
      isInBox(message)
        ? { ...message, place: undefined, text: stands ? message.text : "" }
        : message,
    ),
    value: typed,
  };
}

function splitWords(shown: ReturnedMessage[], value: string) {
  const words = joinWords(shown);
  if (!words) return { typed: value, stands: true };
  if (value === words) return { typed: "", stands: true };
  const above = `${words}\n\n`;
  return value.startsWith(above)
    ? { typed: value.slice(above.length), stands: true }
    : { typed: value, stands: false };
}

function joinWords(messages: ReturnedMessage[]) {
  return messages
    .map(({ text }) => text)
    .filter(Boolean)
    .join("\n\n");
}

/** Where a message is that didn't go out. */
export function whereItIs(
  { text, attachments, place }: ReturnedMessage,
  subject: "It" | "your message",
) {
  if (place === "needs-files-room")
    return `${subject} goes back in the composer once there's room for its ${count(attachments.length, "file")}: a message holds ${MAX_ATTACHMENTS}`;
  if (place === "needs-folder-room") {
    const folders = attachments.filter(({ kind }) => kind === "folder").length;
    return `${subject} goes back in the composer once there's room for its ${count(folders, "folder")}: a message holds ${MAX_FOLDER_ATTACHMENTS}`;
  }
  if (!text)
    return `${subject === "It" ? "Its" : "your"} files are back in the composer`;
  const above = place === "above" ? ", above what you were typing" : "";
  return `${subject}${subject === "It" ? "'s" : " is"} back in the composer${above}`;
}

function count(number: number, noun: string) {
  return number === 1 ? noun : `${number} ${noun}s`;
}

/** `reason` and then `sentence`, whether or not the reason ends with a stop. */
export function thenSay(reason = "", sentence = "") {
  const said = reason.trim();
  if (!said || !sentence) return said || sentence;
  return `${/[.!?…]$/.test(said) ? said : `${said}.`} ${sentence}`;
}

import { useLayoutEffect, type RefObject } from "react";
import {
  giveBackToChat,
  noteBackInBox,
  showBox,
} from "../../helpers/backInComposer";
import {
  attachmentKey,
  type Attachment,
  type WorkspaceAttachment,
} from "../../helpers/workspaceAttachments";
import { useCopilotUIStore, type RefusedMessage } from "../../store";
import type { CameBack } from "./useReturnedText";

interface Args {
  sessionId: string | null;
  inputId: string;
  value: string;
  attachments: Attachment[];
  /** How many more files the box can hold. */
  freeSlots: number;
  putBack: (message: RefusedMessage) => void;
  /** What of them is in the box. */
  cameBackRef: RefObject<CameBack | null>;
  /** What stays in the box as it turns to another chat. */
  keep: (value: string, attachments: Attachment[]) => void;
}

/** Takes back the messages of the box's own chat that didn't go out, in the
 *  order they were sent. One whose files don't fit beside those already there
 *  waits, as none of them may be dropped. When the box turns to another chat,
 *  what is still in it of them goes back to theirs. */
export function useRefusedMessage({
  sessionId,
  inputId,
  value,
  attachments,
  freeSlots,
  putBack,
  cameBackRef,
  keep,
}: Args) {
  const waiting = useCopilotUIStore((state) =>
    sessionId ? state.refusedMessages?.[sessionId] : undefined,
  );
  const takeRefused = useCopilotUIStore((state) => state.takeRefused);
  const isEmpty = !value && attachments.length === 0;

  useLayoutEffect(
    () => (sessionId ? showBox(sessionId, { inputId, freeSlots }) : undefined),
    [sessionId, inputId, freeSlots],
  );

  // Sent or cleared.
  useLayoutEffect(() => {
    if (isEmpty) cameBackRef.current = null;
  }, [isEmpty, cameBackRef]);

  useLayoutEffect(() => {
    const left = cameBackRef.current;
    if (!left || left.sessionId === sessionId) return;
    cameBackRef.current = null;
    const { message, rest } = splitBox(left.message, value, attachments);
    if (!message) return;
    giveBackToChat(left.sessionId, message);
    keep(rest.value, rest.attachments);
  }, [sessionId, value, attachments, keep, cameBackRef]);

  // Drawn in the same commit, so no key can be typed into the old text.
  useLayoutEffect(() => {
    if (!sessionId || !waiting) return;
    const count = countFitting(waiting, freeSlots);
    if (count === 0) return;
    const taken = waiting.slice(0, count);
    noteBackInBox(taken, inputId);
    takeRefused(sessionId, count);
    const earlier = cameBackRef.current ? [cameBackRef.current.message] : [];
    putBack(joined(taken));
    cameBackRef.current = {
      sessionId,
      message: joined([...earlier, ...taken]),
    };
  }, [
    sessionId,
    waiting,
    freeSlots,
    inputId,
    takeRefused,
    putBack,
    cameBackRef,
  ]);
}

function joined(messages: RefusedMessage[]): RefusedMessage {
  return {
    text: messages
      .map(({ text }) => text)
      .filter(Boolean)
      .join("\n\n"),
    attachments: messages.flatMap(({ attachments }) => attachments),
  };
}

/** What is still in the box of `message`, and the rest. Words changed since are
 *  the person's own. */
function splitBox(
  message: RefusedMessage,
  value: string,
  attachments: Attachment[],
) {
  const keys = new Set(message.attachments.map(attachmentKey));
  const files = attachments.filter(
    (attachment): attachment is WorkspaceAttachment =>
      attachment.kind !== "local" && keys.has(attachmentKey(attachment)),
  );
  const above = `${message.text}\n\n`;
  const isWhole = value === message.text;
  const hasWords = !!message.text && (isWhole || value.startsWith(above));
  const left = { text: hasWords ? message.text : "", attachments: files };
  return {
    message: left.text || files.length > 0 ? left : null,
    rest: {
      value: !hasWords ? value : isWhole ? "" : value.slice(above.length),
      attachments: attachments.filter(
        (attachment) => !files.includes(attachment as WorkspaceAttachment),
      ),
    },
  };
}

function countFitting(messages: RefusedMessage[], freeSlots: number) {
  let files = 0;
  const tooMany = messages.findIndex(
    ({ attachments }) => (files += attachments.length) > freeSlots,
  );
  return tooMany === -1 ? messages.length : tooMany;
}

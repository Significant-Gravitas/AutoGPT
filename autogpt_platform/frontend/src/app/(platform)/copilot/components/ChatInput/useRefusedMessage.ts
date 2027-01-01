import { useLayoutEffect } from "react";
import { showBox } from "../../helpers/backInComposer";
import { useCopilotUIStore, type RefusedMessage } from "../../store";

interface Args {
  sessionId: string | null;
  inputId: string;
  /** How many more files the box can hold. */
  freeSlots: number;
  putBack: (message: RefusedMessage) => void;
}

/** Takes back the messages of the box's own chat that didn't go out, in the
 *  order they were sent. One whose files don't fit beside those already there
 *  waits, as none of them may be dropped. */
export function useRefusedMessage({
  sessionId,
  inputId,
  freeSlots,
  putBack,
}: Args) {
  const waiting = useCopilotUIStore((state) =>
    sessionId ? state.refusedMessages?.[sessionId] : undefined,
  );
  const takeRefused = useCopilotUIStore((state) => state.takeRefused);

  useLayoutEffect(
    () => (sessionId ? showBox(sessionId, { inputId, freeSlots }) : undefined),
    [sessionId, inputId, freeSlots],
  );

  // Drawn in the same commit, so no key can be typed into the old text.
  useLayoutEffect(() => {
    if (!sessionId || !waiting) return;
    const count = countFitting(waiting, freeSlots);
    if (count === 0) return;
    takeRefused(sessionId, count);
    const taken = waiting.slice(0, count);
    putBack({
      text: taken
        .map(({ text }) => text)
        .filter(Boolean)
        .join("\n\n"),
      attachments: taken.flatMap(({ attachments }) => attachments),
    });
  }, [sessionId, waiting, freeSlots, takeRefused, putBack]);
}

function countFitting(messages: RefusedMessage[], freeSlots: number) {
  let files = 0;
  const tooMany = messages.findIndex(
    ({ attachments }) => (files += attachments.length) > freeSlots,
  );
  return tooMany === -1 ? messages.length : tooMany;
}

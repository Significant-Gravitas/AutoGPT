import { useInsertionEffect, useLayoutEffect, useRef, useState } from "react";
import {
  admit,
  isInBox,
  returnedTo,
  takeOut,
  useReturnedMessagesStore,
} from "../../returnedMessages";
import type { Attachment } from "../../helpers/workspaceAttachments";
import {
  selectionOf,
  setSelection,
  type FieldSelection,
} from "../CredentialMention/editorHelpers";

interface Args {
  chat: string;
  /** False before the first message, when `chat` only stands for the box. */
  hasBegun: boolean;
  inputId: string;
  value: string;
  setValue: (update: (current: string) => string) => void;
  /** Whether the words stay with the chat when the box goes or turns to
   *  another one. */
  isDraftKept: boolean;
  /** The person's own files, and those of a send that may still fail. */
  others: Attachment[];
  /** False while files dropped on the chat are on their way into the box. */
  isReady: boolean;
  /** Whether the field takes no typing. */
  isFieldOff: boolean;
  /** Called once words are back in a box that held none. */
  onEmptyFilled: () => void;
}

/** Shows in the box what came back to its chat. The files are the store's; the
 *  words go in the field, where a person may be typing: their caret stays in
 *  their own, and a Japanese, Chinese or Korean word being composed is finished
 *  first, as writing to the field cancels it. */
export function useReturnedMessages({
  chat,
  hasBegun,
  inputId,
  value,
  setValue,
  isDraftKept,
  others,
  isReady,
  isFieldOff,
  onEmptyFilled,
}: Args) {
  const messages = useReturnedMessagesStore((state) => state.messages[chat]);
  const change = useReturnedMessagesStore((state) => state.change);
  const [isComposing, setIsComposing] = useState(false);
  const isHeld = !isReady || (isComposing && !isFieldOff);
  const moved = useRef<(FieldSelection & { value: string }) | null>(null);
  const setValueRef = useRef(setValue);
  useInsertionEffect(() => {
    setValueRef.current = setValue;
  });

  useLayoutEffect(() => {
    if (isDraftKept) return;
    return () => {
      if (!returnedTo(chat).some(isInBox)) return;
      setValueRef.current((current) => {
        const left = takeOut(returnedTo(chat), current);
        change(chat, () => left.messages);
        return left.value;
      });
    };
  }, [chat, isDraftKept, change]);

  // What came back before the chat had begun goes along into it.
  const previous = useRef({ chat, hasBegun });
  useLayoutEffect(() => {
    const before = previous.current;
    previous.current = { chat, hasBegun };
    if (before.chat === chat || before.hasBegun || !hasBegun) return;
    const messages = returnedTo(before.chat);
    if (messages.length === 0) return;
    change(before.chat, () => []);
    change(chat, (held) => [...messages, ...held]);
  }, [chat, hasBegun, change]);

  // What is meant for the box before its chat has begun names it by its id.
  const addressed = useReturnedMessagesStore((state) =>
    hasBegun || chat === inputId ? undefined : state.messages[inputId],
  );
  useLayoutEffect(() => {
    if (!addressed) return;
    change(inputId, () => []);
    change(chat, (held) => [...held, ...addressed]);
  }, [addressed, chat, inputId, change]);

  // Cleared, or sent without going through the files.
  const hadWords = useRef(false);
  useLayoutEffect(() => {
    if (hadWords.current && !value)
      change(chat, (held) =>
        held.map((message) =>
          isInBox(message) ? { ...message, text: "" } : message,
        ),
      );
    hadWords.current = !!value;
  }, [chat, value, change]);

  // Drawn in the same commit, so no key can be typed into the old text.
  useLayoutEffect(() => {
    if (isHeld || !messages || messages.every(isInBox)) return;
    const input = document.getElementById(inputId);
    const selection =
      input && input === document.activeElement ? selectionOf(input) : null;
    let isFilled = false;
    setValueRef.current((current) => {
      const held = returnedTo(chat);
      const taken = admit(held, current, others);
      if (taken.messages !== held) change(chat, () => taken.messages);
      if (taken.value === current) return current;
      isFilled = !current.trim();
      const typedFrom = current.length - taken.typedLength;
      const shift = taken.value.length - current.length;
      const shifted = (at: number) => (at < typedFrom ? at : at + shift);
      if (selection && !isFilled)
        moved.current = {
          value: taken.value,
          start: shifted(selection.start),
          end: shifted(selection.end),
        };
      return taken.value;
    });
    if (isFilled) onEmptyFilled();
  }, [chat, messages, others, isHeld, inputId, change, onEmptyFilled]);

  useLayoutEffect(() => {
    if (moved.current?.value !== value) return;
    const input = document.getElementById(inputId);
    if (input) setSelection(input, moved.current);
    moved.current = null;
  }, [value, inputId]);

  return {
    onCompositionStart: () => setIsComposing(true),
    onCompositionEnd: () => setIsComposing(false),
  };
}

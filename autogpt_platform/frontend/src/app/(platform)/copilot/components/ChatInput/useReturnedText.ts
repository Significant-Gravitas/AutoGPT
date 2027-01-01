import { useLayoutEffect, useRef, type RefObject } from "react";
import {
  selectionOf,
  setSelection,
  type FieldSelection,
} from "../CredentialMention/editorHelpers";
import type { RefusedMessage } from "../../store";

/** Messages that came back into the box and haven't left it since, as one. */
export interface CameBack {
  sessionId: string;
  message: RefusedMessage;
}

interface Args {
  inputId: string;
  value: string;
  setValue: (update: (current: string) => string) => void;
  /** Whether the box still shows the draft the text belongs to. */
  isShown: () => boolean;
  disabled: boolean;
  /** What came back into the box before and is still there: it was sent
   *  earlier, so it stays on top. */
  cameBackRef?: RefObject<CameBack | null>;
  /** Called once text is back in a box that held none. */
  onEmptyFilled: () => void;
}

/** Puts text that didn't go out back in the box, above what was typed since. The
 *  person may be typing then, so their caret stays in their own words, and a
 *  Japanese, Chinese or Korean word being composed is finished first: writing to
 *  the field cancels it. */
export function useReturnedText({
  inputId,
  value,
  setValue,
  isShown,
  disabled,
  cameBackRef,
  onEmptyFilled,
}: Args) {
  const isComposing = useRef(false);
  const waiting = useRef<string[]>([]);
  const moved = useRef<(FieldSelection & { value: string }) | null>(null);

  useLayoutEffect(() => {
    if (moved.current?.value !== value) return;
    const input = document.getElementById(inputId);
    if (input) setSelection(input, moved.current);
    moved.current = null;
  }, [value, inputId]);

  function giveBack(text: string) {
    if (isComposing.current && isShown() && !disabled)
      waiting.current.push(text);
    else putBack(text);
  }

  function putBack(text: string) {
    const input = isShown() ? document.getElementById(inputId) : null;
    const selection =
      input && input === document.activeElement ? selectionOf(input) : null;
    let wasEmpty = false;
    setValue((current) => {
      const earlier = cameBackRef?.current?.message.text;
      const top = earlier ? `${earlier}\n\n` : "";
      // The box ends after what came back, or goes on with the person's words.
      const at = top && `${current}\n\n`.startsWith(top) ? top.length : 0;
      const typed = current.slice(at);
      const next = current.slice(0, at)
        ? top + restoreFailedDraft(typed, text)
        : restoreFailedDraft(current, text);
      const shift = next.length - current.length;
      wasEmpty = !current.trim();
      if (!wasEmpty && selection && shift > 0)
        moved.current = {
          value: next,
          start: selection.start + (selection.start < at ? 0 : shift),
          end: selection.end + (selection.end < at ? 0 : shift),
        };
      return next;
    });
    if (input && wasEmpty) onEmptyFilled();
  }

  return {
    giveBack,
    onCompositionStart() {
      isComposing.current = true;
    },
    onCompositionEnd() {
      isComposing.current = false;
      const texts = waiting.current.splice(0);
      if (texts.length > 0) putBack(texts.join("\n\n"));
    },
  };
}

/** A failed send must never cost the user their words. The composer was
 *  cleared eagerly, so the failed message goes back in — and if they started
 *  a new draft during the stream, BOTH are kept: silently picking a winner
 *  deletes the other one for good. */
export function restoreFailedDraft(current: string, failed: string) {
  if (!current.trim() || current === failed) return failed;
  return `${failed}\n\n${current}`;
}

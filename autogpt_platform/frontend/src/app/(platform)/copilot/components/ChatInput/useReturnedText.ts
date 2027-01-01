import { useLayoutEffect, useRef } from "react";
import {
  selectionOf,
  setSelection,
  type FieldSelection,
} from "../CredentialMention/editorHelpers";

interface Args {
  inputId: string;
  value: string;
  setValue: (update: (current: string) => string) => void;
  /** Whether the box still shows the draft the text belongs to. */
  isShown: () => boolean;
  disabled: boolean;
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
      const next = restoreFailedDraft(current, text);
      const shift = next.length - current.length;
      wasEmpty = !current.trim();
      if (!wasEmpty && selection && shift > 0)
        moved.current = {
          value: next,
          start: selection.start + shift,
          end: selection.end + shift,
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

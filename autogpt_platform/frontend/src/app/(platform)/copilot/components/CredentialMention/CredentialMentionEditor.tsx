import { createPortal } from "react-dom";
import {
  useId,
  useLayoutEffect,
  useRef,
  type ChangeEvent,
  type ClipboardEvent,
  type KeyboardEvent,
} from "react";
import { PromptInputTextarea } from "@/components/organisms/PromptInput/PromptInput";
import { parseCredentialMentions } from "./helpers";
import { isKey, isSubmitKey } from "@/lib/keyboard";
import { isTouchDevice } from "@/lib/platform";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import type { MentionInput } from "../ChatInput/useChatMentions";
import { CredentialMentionBadge } from "./CredentialMentionBadge";
import {
  editorSelectionRange,
  mentionInputFor,
  readMentionEditor,
  setEditorCaret,
} from "./editorHelpers";
import { useCredentialMentionEditor } from "./useCredentialMentionEditor";

interface Props {
  id?: string;
  /** Id of text read out with the field when it takes focus. */
  describedBy?: string;
  value: string;
  onChange: (value: string, input: MentionInput) => void;
  onKeyDown: (event: KeyboardEvent<HTMLElement>) => void;
  onPaste?: (event: ClipboardEvent<HTMLElement>) => void;
  onBlur?: () => void;
  onInputReady?: (input: MentionInput) => void;
  onMultilineChange?: (multiline: boolean) => void;
  /** Enter submits on a touch device too. */
  submitOnTouchEnter?: boolean;
  disabled?: boolean;
  placeholder?: string;
  className?: string;
}

/** Where the caret sat right after the edit that produced `value`, so it can
 *  be put back when that edit swaps the textarea for the badge editor or the
 *  other way round. */
interface PendingSelection {
  value: string;
  start: number;
  end: number;
}

function restoreSelection(input: HTMLElement, selection: PendingSelection) {
  if (input instanceof HTMLTextAreaElement)
    input.setSelectionRange(selection.start, selection.end);
  else setEditorCaret(input, selection.start, selection.end);
}

export function CredentialMentionEditor({
  id,
  describedBy,
  value,
  onChange,
  onKeyDown,
  onPaste,
  onBlur,
  onInputReady,
  onMultilineChange,
  submitOnTouchEnter = false,
  disabled,
  placeholder,
  className,
}: Props) {
  const fallbackId = useId();
  const inputId = id ?? fallbackId;
  const rich = parseCredentialMentions(value).some(
    (part) => typeof part !== "string",
  );
  const wasRich = useRef(rich);
  const hasFocus = useRef(false);
  const pendingSelection = useRef<PendingSelection | null>(null);
  const {
    editorRef,
    attachEditor,
    badges,
    resync,
    onCompositionStart,
    onCompositionEnd,
  } = useCredentialMentionEditor(value, onMultilineChange);

  useLayoutEffect(() => {
    const input = document.getElementById(inputId);
    const pending = pendingSelection.current;
    pendingSelection.current = null;
    if (
      input &&
      wasRich.current !== rich &&
      (!isTouchDevice() || hasFocus.current)
    ) {
      input.focus();
      if (pending?.value === value) restoreSelection(input, pending);
    }
    wasRich.current = rich;
    if (rich && editorRef.current)
      onInputReady?.(mentionInputFor(editorRef.current));
  });

  function handleFocus() {
    hasFocus.current = true;
  }

  function handleBlur() {
    hasFocus.current = false;
    onBlur?.();
  }

  function handleInput() {
    const editor = editorRef.current;
    if (!editor) return;
    const next = readMentionEditor(editor);
    const selection = editorSelectionRange(editor);
    pendingSelection.current = selection && { value: next, ...selection };
    onChange(next, mentionInputFor(editor));
    resync();
  }

  function handleTextareaChange(event: ChangeEvent<HTMLTextAreaElement>) {
    const { value: next, selectionStart, selectionEnd } = event.currentTarget;
    pendingSelection.current = {
      value: next,
      start: selectionStart,
      end: selectionEnd,
    };
    onChange(next, event.currentTarget);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    onKeyDown(event);
    if (event.defaultPrevented || !isKey(event, "Enter")) return;
    event.preventDefault();
    // Like the plain textarea: on a phone Enter adds a line and the send
    // button sends, unless the host asked for Enter to send.
    const sends =
      isSubmitKey(event) && (submitOnTouchEnter || !isTouchDevice());
    if (sends) event.currentTarget.closest("form")?.requestSubmit();
    else document.execCommand("insertText", false, "\n");
  }

  function handlePaste(event: ClipboardEvent<HTMLDivElement>) {
    onPaste?.(event);
    if (event.defaultPrevented) return;
    event.preventDefault();
    document.execCommand(
      "insertText",
      false,
      event.clipboardData.getData("text/plain"),
    );
  }

  if (!rich)
    return (
      <PromptInputTextarea
        id={inputId}
        aria-label="Chat message input"
        aria-describedby={describedBy}
        value={value}
        onChange={handleTextareaChange}
        onKeyDown={onKeyDown}
        onPaste={onPaste}
        onFocus={handleFocus}
        onBlur={handleBlur}
        onMultilineChange={onMultilineChange}
        submitOnTouchEnter={submitOnTouchEnter}
        disabled={disabled}
        placeholder={placeholder}
        className={cn("text-left", className)}
      />
    );

  return (
    <>
      {/* Both hold the message, so both stay out of session replays. */}
      <input
        type="hidden"
        name="message"
        value={value}
        className={HIDDEN_FROM_REPLAY}
      />
      <div
        ref={attachEditor}
        id={inputId}
        role="textbox"
        aria-label="Chat message input"
        aria-describedby={describedBy}
        aria-multiline="true"
        aria-disabled={disabled}
        data-slot="input-group-control"
        data-placeholder={placeholder}
        enterKeyHint={submitOnTouchEnter ? "send" : undefined}
        contentEditable={!disabled}
        suppressContentEditableWarning
        onInput={handleInput}
        onKeyDown={handleKeyDown}
        onPaste={handlePaste}
        onCompositionStart={onCompositionStart}
        onCompositionEnd={onCompositionEnd}
        onFocus={handleFocus}
        onBlur={handleBlur}
        className={cn(
          HIDDEN_FROM_REPLAY,
          "max-h-48 min-h-10 w-full overflow-y-auto bg-transparent px-3 py-2 text-left text-body-lg leading-7 break-words whitespace-pre-wrap outline-none empty:before:pointer-events-none empty:before:text-foreground-subtle empty:before:content-[attr(data-placeholder)]",
          disabled && "cursor-not-allowed opacity-50",
          className,
        )}
      />
      {badges.map(({ element, mention }, index) =>
        createPortal(
          <CredentialMentionBadge
            name={mention.name}
            provider={mention.provider}
          />,
          element,
          `${mention.credentialId}-${index}`,
        ),
      )}
    </>
  );
}

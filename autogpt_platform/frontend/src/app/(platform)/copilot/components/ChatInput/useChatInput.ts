import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { isTouchDevice } from "@/lib/platform";
import { useChatUsageOrganization } from "../../ChatUsageOrganizationContext";
import { backInComposer, holdsWords } from "../../helpers/backInComposer";
import { toastSendFailure } from "../../helpers/sendFailureToast";
import { focusComposer } from "./helpers";
import { useChatDraft } from "./useChatDraft";
import { useReturnedText, type CameBack } from "./useReturnedText";
import {
  ChangeEvent,
  FormEvent,
  useEffect,
  useRef,
  useState,
  useLayoutEffect,
  type RefObject,
} from "react";

interface Args {
  onSend: (message: string) => void;
  /** Queues text behind the live turn. While `isStreaming`, a submit goes
   *  here instead of `onSend`. */
  onEnqueue?: (message: string) => void | Promise<void>;
  isStreaming?: boolean;
  /** Attachments can't be queued (the pending endpoint takes text only), so
   *  a submit with any attached stays on the `onSend` path. */
  hasAttachments?: boolean;
  disabled?: boolean;
  /** Allow sending when text is empty (e.g. when files are attached). */
  canSendEmpty?: boolean;
  inputId?: string;
  draftKey?: string;
  autoFocus?: boolean;
  cameBackRef?: RefObject<CameBack | null>;
  /** Names what failed in the toast, e.g. a scheduled send. */
  failureTitle?: string | ((error: unknown) => string);
}

export function useChatInput({
  onSend,
  onEnqueue,
  isStreaming = false,
  hasAttachments = false,
  disabled = false,
  canSendEmpty = false,
  inputId = "chat-input",
  draftKey,
  autoFocus = true,
  cameBackRef,
  failureTitle = "Couldn't send message",
}: Args) {
  const [value, setValue, isShown] = useChatDraft(draftKey);
  const [isSending, setIsSending] = useState(false);
  const [isEnqueueing, setIsEnqueueing] = useState(false);
  // Synchronous guard against double-submit — refs update immediately,
  // unlike state which batches and can leave a gap for a second call.
  const isSubmittingRef = useRef(false);
  const isEnqueueingRef = useRef(false);
  const initialPrompt = useCopilotUIStore((s) => s.initialPrompt);
  const setInitialPrompt = useCopilotUIStore((s) => s.setInitialPrompt);
  const recoveredDraft = useCopilotUIStore((s) => s.recoveredDraft);
  const clearRecoveredDraft = useCopilotUIStore((s) => s.clearRecoveredDraft);
  const notifyMessageSent = useCopilotUIStore((s) => s.notifyMessageSent);

  const { giveBack, onCompositionStart, onCompositionEnd } = useReturnedText({
    inputId,
    value,
    setValue,
    isShown,
    disabled,
    cameBackRef,
    onEmptyFilled() {
      if (autoFocus && !isTouchDevice()) focusComposer(inputId);
    },
  });

  useEffect(
    function consumeInitialPrompt() {
      if (!initialPrompt) return;
      // Guided flows always replace the draft — picking "New skill" after
      // "New scheduled task" must swap the prompt, not keep the stale one.
      setValue(initialPrompt);
      setInitialPrompt(null);
      // Guided flows can prefill while the composer is already mounted
      // (e.g. from a copilot modal) — put the caret in the input so the
      // draft is immediately editable/sendable.
      if (!isTouchDevice()) focusComposer(inputId);
    },
    [initialPrompt, setInitialPrompt, inputId, setValue],
  );

  useLayoutEffect(
    function consumeRecoveredDraft() {
      if (!recoveredDraft) return;
      giveBack(recoveredDraft);
      clearRecoveredDraft();
    },
    [recoveredDraft, clearRecoveredDraft, giveBack],
  );

  // On a phone, focus opens the keyboard over half the thread, so the
  // composer waits for a tap there.
  useEffect(
    function focusOnMount() {
      if (!autoFocus || isTouchDevice()) return;
      focusComposer(inputId);
    },
    [autoFocus, inputId],
  );

  useEffect(
    function focusWhenEnabled() {
      if (!autoFocus || disabled || isTouchDevice()) return;
      focusComposer(inputId);
    },
    [autoFocus, disabled, inputId],
  );

  const organizationId = useChatUsageOrganization();

  async function handleSend(message = value) {
    const trimmedMessage = message.trim();
    if (disabled || isSending || (!trimmedMessage && !canSendEmpty)) return;
    if (isSubmittingRef.current) return;

    isSubmittingRef.current = true;
    setIsSending(true);
    // Clear eagerly: onSend can resolve only when the whole stream finishes,
    // which would leave the sent text sitting in the composer for the entire
    // turn. On failure the draft is restored (see restoreFailedDraft).
    setValue("");
    dismissKeyboard();
    async function sendAndNotify() {
      await onSend(trimmedMessage);
      notifyMessageSent();
    }
    await sendAndNotify()
      .catch((error) => {
        const recovery = backInComposer(holdsWords(inputId));
        giveBack(message);
        toastSendFailure({
          title:
            typeof failureTitle === "function"
              ? failureTitle(error)
              : failureTitle,
          error,
          recovery,
          organizationId,
        });
      })
      .finally(() => {
        isSubmittingRef.current = false;
        setIsSending(false);
      });
  }

  // Deliberately not behind `isSubmittingRef`: in an existing chat `onSend`
  // settles only when the whole answer has streamed, so that guard is what
  // kept Enter from doing anything while Otto answered. A follow-up typed
  // mid-turn is queued, never sent, so it has a guard of its own.
  async function handleEnqueue(message = value) {
    const trimmedMessage = message.trim();
    if (!onEnqueue || disabled || !trimmedMessage) return;
    if (isEnqueueingRef.current) return;

    isEnqueueingRef.current = true;
    setIsEnqueueing(true);
    setValue("");
    dismissKeyboard();
    async function enqueue(send: NonNullable<Args["onEnqueue"]>) {
      await send(trimmedMessage);
    }
    await enqueue(onEnqueue)
      .catch((error) => {
        const recovery = backInComposer(holdsWords(inputId));
        giveBack(message);
        toastSendFailure({
          title: "Couldn't send message",
          error,
          recovery,
          organizationId,
        });
      })
      .finally(() => {
        isEnqueueingRef.current = false;
        setIsEnqueueing(false);
      });
  }

  // A phone keyboard covers the reply that is about to stream in.
  function dismissKeyboard() {
    if (!isTouchDevice()) return;
    const input = document.getElementById(inputId);
    if (input === document.activeElement) input?.blur();
  }

  function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const formData = new FormData(e.currentTarget);
    const field = formData.get("message");
    const message = typeof field === "string" ? field : value;
    if (isStreaming && onEnqueue && !hasAttachments) {
      void handleEnqueue(message);
      return;
    }
    void handleSend(message);
  }

  function handleChange(e: ChangeEvent<HTMLTextAreaElement>) {
    setValue(e.target.value);
  }

  return {
    value,
    setValue,
    handleSend,
    handleEnqueue,
    handleSubmit,
    handleChange,
    isSending,
    isEnqueueing,
    giveBack,
    onCompositionStart,
    onCompositionEnd,
  };
}

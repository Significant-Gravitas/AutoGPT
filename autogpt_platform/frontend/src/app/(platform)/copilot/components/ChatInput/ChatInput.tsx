import { CredentialMentionEditor } from "../CredentialMention/CredentialMentionEditor";
import type { MentionInput } from "./useChatMentions";
import {
  PromptInputButton,
  PromptInputSubmit,
} from "@/components/organisms/PromptInput/PromptInput";
import { isGuidedPrompt } from "@/components/contextual/guidedPrompts";
import { ReportedSendError } from "../../helpers/reportedSendError";
import { toast } from "@/components/molecules/Toast/use-toast";
import {
  InputGroup,
  InputGroupAddon,
} from "@/components/molecules/InputGroup/InputGroup";
import {
  containsLikelySecret,
  findSaveableSecret,
  type SaveableSecret,
} from "@/lib/secret-detection";
import { cn } from "@/lib/utils";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import {
  ClipboardEvent,
  KeyboardEvent,
  ReactNode,
  memo,
  useEffect,
  useInsertionEffect,
  useRef,
  useState,
} from "react";
import { flushSync } from "react-dom";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import {
  type Attachment,
  type WorkspaceAttachment,
  MAX_FOLDER_ATTACHMENTS,
  appendWithinCap,
  attachmentKey,
  MAX_ATTACHMENTS,
  partitionAttachments,
  workspaceFolderToAttachment,
  workspaceItemToAttachment,
} from "../../helpers/workspaceAttachments";
import type { PickedItem } from "./components/WorkspaceFilePicker/useWorkspaceFilePicker";
import { AtResetFilesNotice } from "./components/AtResetFilesNotice";
import { AttachmentCapNotice } from "./components/AttachmentCapNotice";
import { ComposerOverflowMenu } from "./components/ComposerOverflowMenu";
import {
  ComposerPlusMenu,
  type ComposerMenuItem,
} from "./components/ComposerPlusMenu";
import { DryRunToggleButton } from "./components/DryRunToggleButton";
import { FileChips } from "./components/FileChips";
import { MentionConnectDialog } from "./components/MentionConnectDialog";
import { MentionDropdown } from "./components/MentionDropdown";
import { ConnectionPickerDialog } from "./components/ConnectionPicker/ConnectionPickerDialog";
import { NoAIConnectionNotice } from "./components/NoAIConnectionNotice/NoAIConnectionNotice";
import { RecordingButton } from "./components/RecordingButton";
import { RecordingIndicator } from "./components/RecordingIndicator";
import { SaveSecretDialog } from "./components/SaveSecretDialog/SaveSecretDialog";
import { replaceSecret } from "./components/SaveSecretDialog/helpers";
import { SecretPasteNotice } from "./components/SecretPasteNotice";
import { StopButton } from "./components/StopButton";
import { TranscriptionErrorBar } from "./components/TranscriptionErrorBar";
import { WorkspaceFilePicker } from "./components/WorkspaceFilePicker/WorkspaceFilePicker";
import { serializeCredentialMention } from "../CredentialMention/helpers";
import { isTouchDevice } from "@/lib/platform";
import {
  isInBox,
  nextSendOrder,
  returnAndSay,
  useReturnedMessagesStore,
} from "../../returnedMessages";
import { useCopilotUIStore } from "../../store";
import { isTokenDevtoolEnabled } from "../../tokenDevtool/gate";
import { TokenDevtoolDialog } from "../TokenDevtoolBadge/TokenDevtoolDialog";
import {
  sendAtResetFailureTitle,
  SEND_AT_RESET_LABEL,
} from "../SendAtReset/helpers";
import {
  CARD_ICON_BUTTON_CLASS,
  CARD_SEND_BUTTON_CLASS,
  COMPACT_ICON_BUTTON_CLASS,
  COMPACT_SEND_BUTTON_CLASS,
  MOBILE_SEND_BUTTON_CLASS,
  focusComposer,
  getFilesFromClipboard,
} from "./helpers";
import { useChatInput } from "./useChatInput";
import { useDraftKey } from "./useChatDraft";
import { useReturnedMessages } from "./useReturnedMessages";
import { useChatMentions } from "./useChatMentions";
import { useConnectedIntegrations } from "./useConnectedIntegrations";
import { useOnboardingMicGlow } from "./useOnboardingMicGlow";
import { useVoiceRecording } from "./useVoiceRecording";
import {
  ArrowUp02Icon,
  DashboardSpeed02Icon,
  FlashIcon,
  VoiceIcon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  onSend: (
    message: string,
    files?: File[],
    workspaceFiles?: WorkspaceAttachment[],
  ) => void | Promise<void>;
  disabled?: boolean;
  sendDisabled?: boolean;
  isStreaming?: boolean;
  /** The sent message's turn has not started: a Stop now would cancel nothing
   *  on the server and drop the message, so the button only shows progress. */
  isTurnStarting?: boolean;
  isUploadingFiles?: boolean;
  onStop?: () => void;
  /** Called to enqueue a message when copilot is streaming and user has typed text. */
  onEnqueue?: (message: string) => void | Promise<void>;
  placeholder?: string;
  className?: string;
  inputId?: string;
  draftKey?: string;
  /** Off leaves keyboard focus where it is, on mount and when re-enabled. */
  autoFocus?: boolean;
  /** Files dropped onto the chat window by the parent. */
  droppedFiles?: File[];
  /** Called after droppedFiles have been merged into internal state. */
  onDroppedFilesConsumed?: () => void;
  /** When true, the dry-run toggle is disabled (session is active and immutable). */
  hasSession?: boolean;
  /** The chat the box writes to: a message that didn't go out comes back to it.
   *  Also names the chat in the dev-only token readout. */
  sessionId?: string | null;
  /** When true, the submit button is hidden until there is something to send. */
  hideSubmitWhenEmpty?: boolean;
  /** Id of text about the message, read out when the field takes focus. */
  describedBy?: string;
  /** The chips rendered beside the + (new-task state): who the chat goes to,
   *  and where it starts. */
  recipientPicker?: ReactNode;
  /** Card composer: the text always keeps its own row above the controls,
   *  instead of sharing a single pill row until it wraps. Empty state only. */
  stacked?: boolean;
  /** A strip on top of the card composer's box, inside its border. */
  topStrip?: ReactNode;
  /** Starts voice mode from the + menu. Absent when the flag is off. */
  voiceMode?: {
    onStart: () => void;
    disabled?: boolean;
    /** Why it can't start, said in the menu. */
    offReason?: string | null;
  };
  /** The chat's approval-mode selector. Absent when the flag is off. */
  modeSelector?: ReactNode;
  /**
   * Replaces the composer's controls while voice mode is on: typing,
   * attachments and send do nothing hands-free, and a bar of its own above
   * the composer covered the last message's buttons.
   */
  voiceBar?: ReactNode;
  /** Compact composer for side panels: tighter radius, flat shadow, smaller
   *  controls, and no per-message connection chip. */
  variant?: "default" | "compact";
  /** Expert the chat is scoped to. Workspace-file suggestions and the picker
   *  then only offer files from that expert's conversations. */
  expertId?: string | null;
  /** Names that expert in the picker's filter row. */
  expertName?: string | null;
  /** Who the message goes to, named in the secret warning: the expert, or
   *  Otto when unset. */
  assistantName?: string | null;
  /** Attachments stay open during a reply, and a message with attachments
   *  goes to `onSend`, which must hold it until the reply ends. */
  canAttachWhileStreaming?: boolean;
  /** Out of AutoPilot budget with a reset ahead: the text stays editable and
   *  submitting sets it to send at the reset. Text only. */
  atReset?: { onSchedule: (message: string) => Promise<void> };
  /** Why no file can be uploaded into this chat, by the menu, a paste or a
   *  drop. Files of the workspace can still be used. */
  uploadOffReason?: string | null;
  /** For a host whose `onSend` takes text alone: no + menu, and neither a
   *  paste nor `@` adds a file. */
  textOnly?: boolean;
  /** For a host whose messages are short answers: the on-screen keyboard's
   *  Return sends, where it otherwise adds a line. */
  submitOnTouchEnter?: boolean;
}

// memo-boundary: the chat page re-renders on every streamed flush, and the
// composer's props stay the same while the reply streams in. The builder,
// memory and team chats render it from folders the compiler does not cover,
// so their parents do not cache its element.
export const ChatInput = memo(function ChatInput({
  onSend,
  disabled = false,
  sendDisabled = false,
  isStreaming = false,
  isTurnStarting = false,
  isUploadingFiles = false,
  onStop,
  onEnqueue,
  placeholder = "Type your message...",
  className,
  inputId = "chat-input",
  draftKey,
  autoFocus = true,
  droppedFiles,
  onDroppedFilesConsumed,
  hasSession = false,
  sessionId = null,
  hideSubmitWhenEmpty = false,
  describedBy,
  recipientPicker,
  stacked = false,
  topStrip,
  voiceMode,
  modeSelector,
  voiceBar,
  variant = "default",
  expertId = null,
  expertName = null,
  assistantName = null,
  canAttachWhileStreaming = false,
  atReset,
  uploadOffReason = null,
  textOnly = false,
  submitOnTouchEnter = false,
}: Props) {
  const isDryRun = useCopilotUIStore((s) => s.isDryRun);
  const setIsDryRun = useCopilotUIStore((s) => s.setIsDryRun);
  // Still the CHAT_MODE_OPTION flag, which no longer names what it gates: the
  // Fast/Thinking control it was created for is gone. Renaming it means a
  // PostHog change, so it is left until the combined picker restructures
  // these controls anyway. Splitting it now would need two new flags and would
  // hide both survivors until someone created them.
  const showAdvancedComposerControls = useGetFlag(Flag.CHAT_MODE_OPTION);
  const showWorkspaceFiles = useGetFlag(Flag.CHAT_WORKSPACE_FILES);
  const draftStorageKey = useDraftKey(draftKey);
  // Whose returned messages the box shows: before the chat has begun, its own.
  const chat = sessionId ?? draftStorageKey ?? inputId;
  const shownChatRef = useRef(chat);
  useInsertionEffect(() => {
    shownChatRef.current = chat;
  });
  const returned = useReturnedMessagesStore((s) => s.messages[chat]);
  const changeReturned = useReturnedMessagesStore((s) => s.change);
  const returnedFiles = (returned ?? [])
    .filter(isInBox)
    .flatMap((message) => message.attachments);
  const [ownFiles, setOwnFiles] = useState<Attachment[]>([]);
  const attachments = appendWithinCap(returnedFiles, ownFiles).next;
  // The files of a send that is out: if it fails, they come back.
  const sendingRef = useRef<{ files: Attachment[]; order: number } | null>(
    null,
  );
  const [sendingFiles, setSendingFiles] = useState<Attachment[]>([]);
  // How many files the cap turned away on the last attach; 0 hides the notice.
  const [refusedCount, setRefusedCount] = useState(0);
  const [isPickerOpen, setIsPickerOpen] = useState(false);
  const [isMultiline, setIsMultiline] = useState(false);
  const [secretToSave, setSecretToSave] = useState<SaveableSecret | null>(null);

  function handleToggleDryRun() {
    const next = !isDryRun;
    setIsDryRun(next);
    toast({
      title: next ? "Test mode enabled" : "Test mode disabled",
      description: next
        ? "New chats will run workflows in test mode."
        : "New chats will run workflows normally.",
    });
  }

  function addAttachments(incoming: Attachment[]) {
    // Outside the updater: React re-invokes an updater (twice under
    // StrictMode), which would toast the refusal more than once.
    const { next, refused, refusedFolders } = appendWithinCap(
      attachments,
      incoming,
    );
    setOwnFiles([...ownFiles, ...next.slice(attachments.length)]);
    setRefusedCount(refused);
    if (refusedFolders > 0) {
      toast({
        title: `Up to ${MAX_FOLDER_ATTACHMENTS} folders per message`,
        description: `${refusedFolders} not added.`,
      });
    }
  }

  function handleFilesSelected(newFiles: File[]) {
    if (uploadOffReason) {
      toast({ title: uploadOffReason });
      return;
    }
    addAttachments(newFiles.map(toLocalAttachment));
  }

  function handleWorkspaceFileSelected(item: WorkspaceFileItem) {
    addAttachments([workspaceItemToAttachment(item)]);
  }

  // Merge files dropped onto the chat window into internal state.
  useEffect(() => {
    if (droppedFiles && droppedFiles.length > 0) {
      handleFilesSelected(droppedFiles);
      onDroppedFilesConsumed?.();
    }
  }, [droppedFiles, onDroppedFilesConsumed]);

  const hasAttachments = attachments.length > 0;
  const isAtCap = attachments.length >= MAX_ATTACHMENTS;
  // isBusy disables non-essential interactions (attachment menu, voice recording)
  // but must not disable the textarea itself — streaming allows queued messages.
  const isBusy =
    disabled || isUploadingFiles || (isStreaming && !canAttachWhileStreaming);
  // The textarea is only truly disabled when the session is unavailable, not
  // during normal streaming (users can type and queue the next message).
  const isTextareaDisabled = disabled || isUploadingFiles;

  async function sendWithAttachments(message: string) {
    const { localFiles, workspaceAttachments } =
      partitionAttachments(attachments);
    // Attached before the plan stopped, or before that was known.
    if (localFiles.length > 0 && uploadOffReason) {
      toast({ title: uploadOffReason });
      throw new ReportedSendError(uploadOffReason);
    }
    // Chips clear eagerly for the same reason the text does (see
    // useChatInput.handleSend); a failed send gives them back with it.
    const sending = { files: attachments, order: nextSendOrder() };
    sendingRef.current = sending;
    setSendingFiles(attachments);
    setOwnFiles([]);
    changeReturned(chat, (messages) =>
      messages.filter((message) => !isInBox(message)),
    );
    setRefusedCount(0);
    const files = localFiles.length > 0 ? localFiles : undefined;
    const workspaceFiles =
      workspaceAttachments.length > 0 ? workspaceAttachments : undefined;
    await onSend(message, files, workspaceFiles);
    if (sendingRef.current !== sending) return;
    sendingRef.current = null;
    setSendingFiles([]);
  }

  function giveBack(text: string, from: "send" | "queue") {
    // Sent before the chat had begun: it belongs to the one that came of it.
    const own = sessionId ? chat : shownChatRef.current;
    const sending = from === "send" ? sendingRef.current : null;
    if (sending) {
      sendingRef.current = null;
      flushSync(() => setSendingFiles([]));
    }
    return returnAndSay(own, {
      text,
      attachments: sending?.files ?? [],
      order: sending?.order,
    });
  }

  const { value, setValue, handleSubmit, handleEnqueue, isEnqueueing } =
    useChatInput({
      onSend: atReset?.onSchedule ?? sendWithAttachments,
      onEnqueue,
      isStreaming,
      hasAttachments,
      // A scheduled send carries text only, so attachments hold it back.
      disabled: isTextareaDisabled || (atReset ? hasAttachments : sendDisabled),
      canSendEmpty: hasAttachments && !atReset,
      inputId,
      draftKey,
      autoFocus,
      giveBack,
      failureTitle: atReset ? sendAtResetFailureTitle : undefined,
    });

  const integrations = useConnectedIntegrations(expertId);

  const mentions = useChatMentions({
    enabled: !isBusy,
    value,
    setValue,
    addWorkspaceFile: handleWorkspaceFileSelected,
    addWorkspaceFolder: (folder, subfolderCount) =>
      addAttachments([workspaceFolderToAttachment(folder, subfolderCount)]),
    expertId,
    // Files and folders become attachments, so the cap closes them off;
    // integrations only edit the text and stay available.
    includeWorkspaceFiles: showWorkspaceFiles && !isAtCap && !textOnly,
    integrations,
  });

  const {
    isRecording,
    isTranscribing,
    transcriptionError,
    hasFailedRecording,
    isRecordingUnreadable,
    retryTranscription,
    downloadFailedRecording,
    dismissTranscriptionError,
    elapsedTime,
    startRecording,
    toggleRecording,
    handleKeyDown: voiceHandleKeyDown,
    showMicButton,
    isInputDisabled,
    audioStream,
  } = useVoiceRecording({
    setValue,
    disabled: isTextareaDisabled,
    value,
    inputId,
    isStreaming,
  });
  // The mic button is also the Stop control, so it stays on while it records,
  // even once the box is off. Record again follows it.
  const isMicDisabled =
    isTranscribing || (!isRecording && (disabled || isStreaming));

  const { isGlowing: isMicGlowing, dismissGlow } = useOnboardingMicGlow({
    isTranscribing,
  });

  const { onCompositionStart, onCompositionEnd } = useReturnedMessages({
    chat,
    hasBegun: !!sessionId,
    inputId,
    value,
    setValue,
    isDraftKept: draftStorageKey !== null,
    others: [...ownFiles, ...sendingFiles],
    isReady: !droppedFiles?.length,
    isFieldOff: isInputDisabled,
    onEmptyFilled() {
      if (autoFocus && !isTouchDevice()) focusComposer(inputId);
    },
  });

  function handleChange(nextValue: string, input: MentionInput) {
    if (isRecording) return;
    setValue(nextValue);
    mentions.detect(input);
  }

  function handleKeyDown(e: KeyboardEvent<HTMLElement>) {
    if (mentions.onKeyDown(e)) return;
    voiceHandleKeyDown(e);
  }

  function handlePaste(e: ClipboardEvent<HTMLElement>) {
    if (isBusy || atReset || textOnly) return;
    const files = getFilesFromClipboard(e.clipboardData);
    if (files.length === 0) return;
    e.preventDefault();
    handleFilesSelected(files);
  }

  const saveableSecret = findSaveableSecret(value);

  // The key leaves the message for a reference to the saved connection, which
  // shows as a badge and names the exact account to Otto. A change from
  // outside the box, so the caret is put back after it.
  function handleSecretSaved(credential: CredentialsMetaResponse) {
    const secret = secretToSave;
    setSecretToSave(null);
    if (!secret) return;
    const next = replaceSecret(
      value,
      secret.value,
      serializeCredentialMention({
        credentialId: credential.id,
        provider: credential.provider,
        name: credential.title?.trim() || secret.service,
      }),
    );
    if (!next) return;
    setValue(next.value);
    mentions.placeCaret(next.caret);
  }

  const resolvedPlaceholder = isRecording
    ? ""
    : isTranscribing
      ? "Transcribing..."
      : placeholder;

  // Narrows to string, so the render site needn't re-test sessionId.
  const devtoolSessionId = isTokenDevtoolEnabled() ? sessionId : null;
  const canSend =
    !disabled &&
    (atReset
      ? !!value.trim() && !hasAttachments
      : !sendDisabled && (!!value.trim() || hasAttachments)) &&
    !isRecording &&
    !isTranscribing;
  // The pending endpoint takes text only, so attachments are queued through
  // `onSend`, and only by a host that holds them until the reply ends.
  const canQueue = hasAttachments ? canAttachWhileStreaming : !!onEnqueue;

  function handleClearGuidedPrompt() {
    // Only discard untouched guided prompts — never a draft the user typed
    // or edited themselves.
    if (isGuidedPrompt(value)) setValue("");
  }

  function handlePickerConfirmed(items: PickedItem[]) {
    addAttachments(
      items.map((item) =>
        item.kind === "folder"
          ? workspaceFolderToAttachment(item.folder, item.subfolderCount)
          : workspaceItemToAttachment(item.file),
      ),
    );
  }

  function handleRemoveAttachment(index: number) {
    const key = attachmentKey(attachments[index]);
    const isOther = (held: Attachment) => attachmentKey(held) !== key;
    setOwnFiles(ownFiles.filter(isOther));
    changeReturned(chat, (messages) =>
      messages.map((message) =>
        isInBox(message)
          ? { ...message, attachments: message.attachments.filter(isOther) }
          : message,
      ),
    );
    // Removing one frees a slot, so the count the notice quotes is now stale.
    setRefusedCount(0);
  }

  const isCompact = variant === "compact";
  // Voice mode, model tier and the dev token readout sit behind the +
  // instead of as icons in the tray; the last two open in a dialog.
  const [plusPanel, setPlusPanel] = useState<"model" | "devtool" | null>(null);
  const showModelControl =
    !stacked && !isCompact && (!hasSession || !isStreaming);
  if (!showModelControl && plusPanel === "model") {
    setPlusPanel(null);
  }
  const plusMenuItems: ComposerMenuItem[] = [
    ...(voiceMode
      ? [
          {
            key: "voice",
            label: "Voice mode",
            icon: VoiceIcon,
            disabled: voiceMode.disabled,
            offReason: voiceMode.offReason,
            onSelect: voiceMode.onStart,
          },
        ]
      : []),
    ...(showModelControl
      ? [
          {
            key: "model",
            label: "Model and connection",
            icon: FlashIcon,
            onSelect: () => setPlusPanel("model"),
          },
        ]
      : []),
    ...(devtoolSessionId
      ? [
          {
            key: "devtool",
            label: "Token usage",
            icon: DashboardSpeed02Icon,
            onSelect: () => setPlusPanel("devtool"),
          },
        ]
      : []),
  ];
  const iconButtonClass = stacked
    ? CARD_ICON_BUTTON_CLASS
    : isCompact
      ? COMPACT_ICON_BUTTON_CLASS
      : undefined;
  const sendButtonClass = stacked
    ? CARD_SEND_BUTTON_CLASS
    : isCompact
      ? COMPACT_SEND_BUTTON_CLASS
      : MOBILE_SEND_BUTTON_CLASS;

  // Per-message settings sit behind the "..." button, so the row stays
  // usable at phone width.
  const showDryRunToggle = showAdvancedComposerControls && !hasSession;
  const hasOverflowControls = !!modeSelector || showDryRunToggle;

  return (
    <form
      onSubmit={handleSubmit}
      onCompositionStart={onCompositionStart}
      onCompositionEnd={onCompositionEnd}
      className={cn("relative flex-1", className)}
    >
      {mentions.isOpen && (
        <MentionDropdown
          trigger={mentions.trigger}
          options={mentions.options}
          showFiles={mentions.showFiles}
          hasIntegrations={mentions.hasIntegrations}
          isLoading={mentions.isLoading}
          isError={mentions.isError}
          highlightedIndex={mentions.highlightedIndex}
          highlightedRef={mentions.highlightedRef}
          onSelect={mentions.accept}
          onHighlight={mentions.setHighlightedIndex}
        />
      )}
      <NoAIConnectionNotice enabled={!hasSession} />
      {/* GPT-style composer: a single pill row — plus on the left, textarea
          in the middle, quiet toggles + mic + send on the right. items-end
          keeps the controls pinned to the bottom edge as the textarea grows. */}
      <InputGroup
        className={cn(
          "relative z-raised flex-col overflow-hidden !rounded-4xl border-border-base shadow-composer has-[[data-slot=input-group-control]:focus-visible]:border-border-strong has-[[data-slot=input-group-control]:focus-visible]:ring-0 max-md:!rounded-3xl",
          // Card composer: a hairline border and a shallow drop instead of
          // the pill's deep shadow, so it reads as a surface the text sits on.
          stacked &&
            "gap-3 !rounded-3xl border-border-base px-3.5 pt-3 pb-3.5 shadow-sm has-[[data-slot=input-group-control]:focus-visible]:border-border-strong",
          isCompact &&
            "!rounded-xl border-border-base shadow-message-table has-[[data-slot=input-group-control]:focus-visible]:border-foreground-subtle",
          isRecording &&
            "border-error ring-1 ring-error has-[[data-slot=input-group-control]:focus-visible]:border-error has-[[data-slot=input-group-control]:focus-visible]:ring-error",
        )}
      >
        {topStrip && (
          <div className="-mx-3.5 -mt-3 self-stretch border-b border-separator bg-surface-muted px-3.5 py-3 empty:hidden">
            {topStrip}
          </div>
        )}
        {voiceBar}
        {!voiceBar && transcriptionError && hasFailedRecording && (
          <TranscriptionErrorBar
            message={transcriptionError}
            isRetrying={isTranscribing}
            onRetry={isRecordingUnreadable ? undefined : retryTranscription}
            onRecordAgain={isRecordingUnreadable ? startRecording : undefined}
            isRecordAgainDisabled={isMicDisabled}
            onDownload={downloadFailedRecording}
            onDismiss={dismissTranscriptionError}
            className={stacked ? undefined : "mt-1.5"}
          />
        )}
        {refusedCount > 0 && (
          <AttachmentCapNotice
            refusedCount={refusedCount}
            onDismiss={() => setRefusedCount(0)}
            className={stacked ? undefined : "mt-1.5"}
          />
        )}
        {atReset && hasAttachments && (
          <AtResetFilesNotice className={stacked ? undefined : "mt-1.5"} />
        )}
        <SecretPasteNotice
          visible={containsLikelySecret(value)}
          assistantName={assistantName ?? "Otto"}
          saveable={saveableSecret}
          onSave={() => setSecretToSave(saveableSecret)}
          className={stacked ? undefined : "mt-1.5"}
        />
        <FileChips
          attachments={attachments}
          onRemove={handleRemoveAttachment}
          isUploading={isUploadingFiles}
          stacked={stacked}
        />
        <div
          className={cn(
            "flex w-full flex-wrap",
            stacked || isCompact ? "items-center" : "items-end",
            // Space between rows when chips push the buttons onto a second
            // one; the text above takes its share back (-mb-2).
            stacked && "gap-y-2",
            // tailwind-merge drops `flex` for `hidden`: the draft and the
            // attachments survive the round trip through voice mode.
            voiceBar && "hidden",
          )}
        >
          {(!textOnly || recipientPicker) && (
            <InputGroupAddon
              align="inline-start"
              className={cn(
                "relative order-none gap-1 py-1 pl-1.5",
                stacked && "gap-1.5 p-0",
                isCompact && "gap-0.5 py-1 pl-1",
              )}
            >
              {!textOnly && (
                <ComposerPlusMenu
                  onFilesSelected={handleFilesSelected}
                  onUseWorkspaceFile={() => setIsPickerOpen(true)}
                  onClearGuidedPrompt={handleClearGuidedPrompt}
                  disabled={isBusy || !!atReset}
                  isAtCap={isAtCap}
                  uploadOffReason={uploadOffReason}
                  extraItems={plusMenuItems}
                  className={
                    stacked
                      ? cn(
                          CARD_ICON_BUTTON_CLASS,
                          "[&_svg]:transition-transform [&_svg]:duration-200 [&[aria-expanded=true]_svg]:rotate-45",
                        )
                      : iconButtonClass
                  }
                />
              )}
              {recipientPicker}
            </InputGroupAddon>
          )}
          {/* Must be a real flex item: `order`/`w-full` are ignored on a
              `display: contents` box, which is what PromptInputBody was. */}
          <div
            className={cn(
              "relative",
              stacked || isMultiline
                ? "order-first w-full"
                : "min-w-0 flex-1 max-md:order-first max-md:w-full max-md:basis-full",
              stacked && "-mb-2",
            )}
          >
            <CredentialMentionEditor
              id={inputId}
              describedBy={describedBy}
              value={value}
              onInputReady={mentions.bindInput}
              onChange={handleChange}
              onKeyDown={handleKeyDown}
              onPaste={handlePaste}
              onBlur={mentions.close}
              disabled={isInputDisabled}
              placeholder={resolvedPlaceholder}
              onMultilineChange={setIsMultiline}
              submitOnTouchEnter={submitOnTouchEnter}
              className={cn(
                "max-md:max-h-32",
                stacked && "px-0.5 py-1",
                isCompact && "text-body leading-5 md:text-body md:leading-5",
              )}
            />
            {isRecording && !value && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <RecordingIndicator
                  elapsedTime={elapsedTime}
                  audioStream={audioStream}
                />
              </div>
            )}
          </div>
          <InputGroupAddon
            align="inline-end"
            className={cn(
              "order-none ml-auto gap-1 py-1 pr-1.5",
              stacked && "gap-1.5 p-0",
              isCompact && "gap-0.5 py-1 pr-1",
            )}
          >
            {hasOverflowControls && (
              <ComposerOverflowMenu
                forceClosed={!!voiceBar}
                className={iconButtonClass}
              >
                {modeSelector}
                {showDryRunToggle && (
                  <DryRunToggleButton
                    isDryRun={isDryRun}
                    onToggle={handleToggleDryRun}
                  />
                )}
              </ComposerOverflowMenu>
            )}
            {showMicButton && (
              <RecordingButton
                isRecording={isRecording}
                isTranscribing={isTranscribing}
                isStreaming={isStreaming}
                disabled={isMicDisabled}
                highlight={isMicGlowing}
                className={iconButtonClass}
                onClick={() => {
                  dismissGlow();
                  toggleRecording();
                }}
              />
            )}
            {isStreaming && canSend && canQueue && (
              <PromptInputButton
                aria-label="Queue message"
                tooltip="Queue message"
                variant="default"
                disabled={isEnqueueing}
                type={hasAttachments ? "submit" : "button"}
                onClick={
                  hasAttachments ? undefined : () => void handleEnqueue()
                }
                className={cn(
                  "size-[2.625rem] rounded-pill border-action bg-action text-action-foreground hover:border-action-hover hover:bg-action-hover disabled:border-border-base disabled:bg-surface-active disabled:text-action-foreground disabled:opacity-100",
                  sendButtonClass,
                )}
              >
                <Icon icon={ArrowUp02Icon} className="size-4" />
              </PromptInputButton>
            )}
            {isStreaming && isTurnStarting ? (
              <PromptInputSubmit
                status="submitted"
                aria-label="Sending"
                className={sendButtonClass}
              />
            ) : isStreaming ? (
              <StopButton onStop={onStop} className={sendButtonClass} />
            ) : atReset ? (
              <PromptInputSubmit
                disabled={!canSend}
                aria-label={SEND_AT_RESET_LABEL}
                className={cn(sendButtonClass, "!w-auto px-4 font-medium")}
              >
                {SEND_AT_RESET_LABEL}
              </PromptInputSubmit>
            ) : hideSubmitWhenEmpty && !canSend ? null : (
              <PromptInputSubmit
                disabled={!canSend}
                className={sendButtonClass}
              />
            )}
          </InputGroupAddon>
        </div>

        <span id={`${inputId}-hint`} className="sr-only">
          Press Enter to send, Shift+Enter for new line, Space to record voice
        </span>
      </InputGroup>
      {showModelControl && (
        <ConnectionPickerDialog
          connectionLocked={hasSession}
          open={plusPanel === "model"}
          onOpenChange={(open) => setPlusPanel(open ? "model" : null)}
        />
      )}
      {devtoolSessionId && (
        <TokenDevtoolDialog
          sessionId={devtoolSessionId}
          open={plusPanel === "devtool"}
          onOpenChange={(open) => setPlusPanel(open ? "devtool" : null)}
        />
      )}
      {showWorkspaceFiles && (
        <WorkspaceFilePicker
          key={expertId ?? "everyone"}
          isOpen={isPickerOpen}
          onClose={() => setIsPickerOpen(false)}
          onConfirm={handlePickerConfirmed}
          expertId={expertId}
          expertName={expertName}
        />
      )}
      {secretToSave && (
        <SaveSecretDialog
          secret={secretToSave}
          assistantName={assistantName ?? "Otto"}
          expertId={expertId}
          expertName={expertName}
          onCancel={() => setSecretToSave(null)}
          onSaved={handleSecretSaved}
        />
      )}
      <MentionConnectDialog
        request={mentions.connectRequest}
        expertId={expertId}
        expertName={expertName}
        onCancel={mentions.cancelConnect}
        onConnected={mentions.resumeAfterConnect}
      />
    </form>
  );
});

function toLocalAttachment(file: File): Attachment {
  return { kind: "local", file };
}

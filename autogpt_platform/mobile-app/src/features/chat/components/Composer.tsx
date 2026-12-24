import { Mic01Icon } from "@hugeicons/core-free-icons";
import { useRef, useState } from "react";
import { StyleSheet, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { IconButton } from "@/components/IconButton";
import { tapSend } from "@/lib/haptics";
import { useMountEffect } from "@/lib/useMountEffect";
import { createStyles, spacing, type, useScheme } from "@/lib/theme";

import { isUploading, type Attachment } from "../attachmentHelpers";
import { appendDictation } from "../dictationHelpers";
import { flushDrafts, readDraft, saveDraft } from "../drafts";
import { useDictation, type DictationShortcut } from "../useDictation";
import { AttachmentChips } from "./AttachmentChips";
import { ComposerField } from "./ComposerField";
import { DictationField } from "./DictationField";

interface Props {
  onSend: (text: string) => boolean | Promise<boolean>;
  onStop?: () => void;
  isBusy?: boolean;
  isDisabled?: boolean;
  isSendDisabled?: boolean;
  placeholder?: string;
  onAttach?: () => void;
  attachments?: Attachment[];
  onRemoveAttachment?: (id: string) => void;
  onRetryAttachment?: (id: string) => void;
  /** Starts the field with this text, focused, ready to finish and send. */
  initialText?: string;
  /** Keeps what is typed as this chat's draft and starts the field with it. */
  draftID?: string;
  /** Focus the field on mount; by default only when `initialText` is given. */
  autoFocus?: boolean;
  takeDictationShortcut?: () => DictationShortcut | undefined;
}

export function Composer({
  onSend,
  onStop,
  isBusy,
  isDisabled,
  isSendDisabled,
  placeholder = "Ask anything",
  onAttach,
  attachments = [],
  onRemoveAttachment,
  onRetryAttachment,
  initialText,
  draftID,
  autoFocus = !!initialText,
  takeDictationShortcut,
}: Props) {
  const styles = useStyles();
  const scheme = useScheme();
  // Read once: later saves never write back into the field.
  const [text, setText] = useState(
    () => initialText ?? (draftID ? readDraft(draftID) : ""),
  );
  // The latest text, for writes that land after a render (dictation, a send).
  const textRef = useRef(text);
  const [isSending, setIsSending] = useState(false);
  // State lands a render late; the ref stops a second press in the same frame.
  const isSendingRef = useRef(false);
  const insets = useSafeAreaInsets();
  const dictation = useDictation({
    getDraft: () => text,
    onText: (dictated) => writeText(appendDictation(textRef.current, dictated)),
  });
  useMountEffect(() => {
    const shortcut = takeDictationShortcut?.();
    if (shortcut) void dictation.start(shortcut);
    // Leaving the chat saves at once rather than after the typing pause.
    return () => {
      if (draftID) flushDrafts();
    };
  });
  const hasReadyFile = attachments.some((item) => item.status === "ready");
  // The main button dictates until there is something to send.
  const dictatesFirst = !isBusy && text.trim().length === 0 && attachments.length === 0;
  const canSend =
    (text.trim().length > 0 || hasReadyFile) &&
    !isUploading(attachments) &&
    !isBusy &&
    !isDisabled &&
    !isSendDisabled &&
    !isSending;

  function writeText(next: string) {
    textRef.current = next;
    setText(next);
    if (draftID) saveDraft(draftID, next);
  }

  // The text stays until the send is accepted, so a failure keeps it.
  async function handleSend() {
    if (!canSend || isSendingRef.current) return;
    isSendingRef.current = true;
    setIsSending(true);
    const sent = text.trim();
    try {
      if (await onSend(sent)) {
        tapSend();
        // Text typed while the send was being accepted stays in the field.
        if (textRef.current.trim() === sent) writeText("");
      }
    } finally {
      isSendingRef.current = false;
      setIsSending(false);
    }
  }

  function handleDictate() {
    void dictation.start();
  }

  function handleCancelDictation() {
    void dictation.cancel();
  }

  function handleUseDictation() {
    void dictation.confirm();
  }

  const body = dictation.isActive ? (
    <DictationField
      text={text}
      recorder={dictation.recorder}
      isTranscribing={dictation.isTranscribing}
      onCancel={handleCancelDictation}
      onConfirm={handleUseDictation}
    />
  ) : (
    <ComposerField
      text={text}
      onChangeText={writeText}
      autoFocus={autoFocus}
      placeholder={placeholder}
      canSend={canSend}
      onSend={handleSend}
      onStop={onStop}
      onAttach={onAttach}
      isBusy={isBusy}
      isDisabled={isDisabled}
      trailing={
        isBusy || dictatesFirst ? null : (
          <IconButton
            icon={Mic01Icon}
            label="Dictate"
            onPress={handleDictate}
            disabled={isDisabled}
          />
        )
      }
      action={
        dictatesFirst ? (
          <IconButton
            icon={Mic01Icon}
            label="Dictate"
            onPress={handleDictate}
            disabled={isDisabled}
            variant="primary"
          />
        ) : undefined
      }
    />
  );

  return (
    <View style={[styles.wrap, { paddingBottom: insets.bottom + spacing.sm }]}>
      {dictation.error ? <Text style={styles.error}>{dictation.error}</Text> : null}
      {attachments.length > 0 ? (
        <AttachmentChips
          attachments={attachments}
          onRemove={onRemoveAttachment}
          onRetry={onRetryAttachment}
        />
      ) : null}
      <View style={[styles.card, scheme === "light" && styles.shadow]}>{body}</View>
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  wrap: {
    paddingHorizontal: spacing.md,
    paddingTop: spacing.sm,
    backgroundColor: colors.background,
  },
  card: {
    borderRadius: 28,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.borderBase,
    backgroundColor: colors.background,
  },
  shadow: {
    shadowColor: "#000000",
    shadowOpacity: 0.08,
    shadowRadius: 14,
    shadowOffset: { width: 0, height: 6 },
    elevation: 4,
  },
  error: {
    ...type.small,
    color: colors.error,
    paddingHorizontal: spacing.sm,
    paddingBottom: spacing.sm,
  },
}));

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { AppState, Text, View } from "react-native";
import { KeyboardStickyView } from "react-native-keyboard-controller";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { FLOATING_HEADER_HEIGHT } from "@/components/FloatingHeader";
import { Toast } from "@/components/Toast";
import { useToast } from "@/components/useToast";
import { PushPrimer } from "@/features/push/PushPrimer";
import { usePushPrimer } from "@/features/push/usePushPrimer";
import { liveActivitiesOnNow } from "@/features/taskActivity/liveActivitySwitch";
import {
  endSeenTaskActivity,
  endTaskActivity,
  startTaskActivity,
} from "@/features/taskActivity/taskActivity";
import type { SessionDetail } from "@/lib/api/chat";
import { expertKeys, type Expert } from "@/lib/api/experts";
import { tapSend, tapStop } from "@/lib/haptics";
import { createStyles, spacing, type } from "@/lib/theme";

import { composerPlaceholder } from "../composerPlaceholder";
import { readDraft, saveDraft } from "../drafts";
import { appendQuote } from "../quote";
import { groupTurns } from "../turns";
import { useAttachments } from "../useAttachments";
import { useChatThread } from "../useChatThread";
import { useMessageList } from "../useMessageList";
import { Composer } from "./Composer";
import { MessageList } from "./MessageList";
import { ApprovalQueue } from "./ApprovalQueue/ApprovalQueue";
import { ScrollToEndButton } from "./ScrollToEndButton";
import { SelectTextSheet } from "./SelectTextSheet";

interface Props {
  sessionID: string;
  detail: SessionDetail;
  /** The detail came from the cache, so the thread checks the server on mount. */
  isCached: boolean;
  /** Who the chat is with; null until their name has loaded. */
  recipientName: string | null;
  /** The chat's panel saved a draft: a new key starts the composer afresh with it. */
  draft?: { key: number; focus: boolean } | null;
  onDraftSent?: () => void;
}

export function ChatThread({
  sessionID,
  detail,
  isCached,
  recipientName,
  draft,
  onDraftSent,
}: Props) {
  const primer = usePushPrimer();
  const queryClient = useQueryClient();
  const {
    messages,
    status,
    errorMessage,
    isBusy,
    send,
    stop,
    hasEarlier,
    isLoadingEarlier,
    loadEarlier,
    followServerTurn,
  } = useChatThread({
    sessionID,
    detail,
    isCached,
    onFirstSend: handleFirstSend,
    onSent: handleSent,
    onReplySeen: handleReplySeen,
    onRefused: handleRefused,
  });
  const files = useAttachments(sessionID);
  const { toast, show: showToast } = useToast();
  const insets = useSafeAreaInsets();
  // The chat's header floats over the thread, which starts below it.
  const topInset = insets.top + FLOATING_HEADER_HEIGHT;
  const list = useMessageList(topInset);
  const styles = useStyles();
  const line = files.message ?? errorMessage;
  // The message open to select a part of, and a key bumped by each quote so
  // the composer starts afresh from the draft holding it.
  const [selecting, setSelecting] = useState<string | null>(null);
  const [quoteCount, setQuoteCount] = useState(0);

  function sendAndAnchor(text: string, withFiles: boolean) {
    const turnCount = groupTurns(messages).length;
    const isSent = withFiles ? send(text, files.readyFiles) : send(text);
    if (isSent) list.anchorNextTurn(turnCount);
    return isSent;
  }

  function handleSend(text: string) {
    const isSent = sendAndAnchor(text, true);
    if (isSent) files.clear();
    if (isSent && draft?.focus) onDraftSent?.();
    return isSent;
  }

  // Card answers go out on their own, without the composer's attachments.
  function handleAnswer(text: string) {
    const isSent = sendAndAnchor(text, false);
    if (isSent) tapSend();
    return isSent;
  }

  function handleTurnFollows() {
    void followServerTurn().catch(() => undefined);
  }

  function handleFirstSend() {
    void primer.offer();
  }

  // The lock screen follows a task started here, until it is seen to finish.
  function handleSent() {
    if (!liveActivitiesOnNow(queryClient)) return;
    void startTaskActivity({
      sessionID,
      expertID: detail.expert_id,
      experts: queryClient.getQueryData<Expert[]>(expertKeys.list),
    });
  }

  function handleReplySeen() {
    if (AppState.currentState === "active") void endSeenTaskActivity(sessionID);
  }

  // No turn runs, so nothing would ever end it.
  function handleRefused() {
    void endTaskActivity(sessionID);
  }

  function handleAttach() {
    void files.attach();
  }

  function handleStop() {
    tapStop();
    void stop();
  }

  function handleSelectText(text: string) {
    setSelecting(text);
  }

  function handleCloseSelect() {
    setSelecting(null);
  }

  function handleAddQuote(selection: string) {
    saveDraft(sessionID, appendQuote(readDraft(sessionID), selection));
    setSelecting(null);
    setQuoteCount((count) => count + 1);
  }

  function handleLoadEarlier() {
    void loadEarlier().catch(() => undefined);
  }

  return (
    <View style={styles.thread}>
      <MessageList
        sessionID={sessionID}
        expertID={detail.expert_id}
        messages={messages}
        status={status}
        hasEarlier={hasEarlier}
        isLoadingEarlier={isLoadingEarlier}
        onLoadEarlier={handleLoadEarlier}
        onSend={handleAnswer}
        onToast={showToast}
        onSelectText={handleSelectText}
        topInset={topInset}
        listRef={list.listRef}
        blankSpace={list.blankSpace}
        composerHeight={list.composerHeight}
        isAnchored={list.isAnchored}
        onEndVisible={list.setIsAtEnd}
        onViewportLayout={list.handleViewportLayout}
        onLastTurnLayout={list.handleLastTurnLayout}
        onLoad={list.jumpToEnd}
      />
      <KeyboardStickyView
        // The composer's safe-area padding tucks under the keyboard once it opens.
        offset={{ closed: 0, opened: insets.bottom }}
        style={styles.dock}
      >
        <View onLayout={list.handleComposerLayout}>
          {!list.isAtEnd && messages.length > 0 ? (
            <ScrollToEndButton onPress={list.scrollToEnd} />
          ) : null}
          <ApprovalQueue
            sessionID={sessionID}
            isBusy={isBusy}
            recipientName={recipientName}
            onTurnFollows={handleTurnFollows}
            onToast={showToast}
          />
          {line ? <Text style={styles.error}>{line}</Text> : null}
          <Composer
            key={`${draft?.key ?? 0}:${quoteCount}`}
            draftID={sessionID}
            autoFocus={quoteCount > 0 || !!draft?.focus}
            placeholder={composerPlaceholder(recipientName)}
            onSend={handleSend}
            onStop={handleStop}
            isBusy={isBusy}
            onAttach={handleAttach}
            attachments={files.attachments}
            onRemoveAttachment={files.remove}
            onRetryAttachment={files.retry}
          />
        </View>
      </KeyboardStickyView>
      {selecting !== null ? (
        <SelectTextSheet
          text={selecting}
          onClose={handleCloseSelect}
          onAddToChat={handleAddQuote}
        />
      ) : null}
      {toast ? <Toast toast={toast} /> : null}
      <PushPrimer isVisible={primer.isVisible} onDone={primer.close} />
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  thread: { flex: 1 },
  dock: { position: "absolute", left: 0, right: 0, bottom: 0 },
  error: {
    ...type.small,
    color: colors.error,
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.sm,
    backgroundColor: colors.background,
  },
}));

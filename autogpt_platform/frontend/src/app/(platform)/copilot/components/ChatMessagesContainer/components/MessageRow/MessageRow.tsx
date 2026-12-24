import { memo, type ReactNode, useContext } from "react";
import type { ToolUIPart, UIDataTypes, UIMessage, UITools } from "ai";
import { Text } from "@/components/atoms/Text/Text";
import {
  Message,
  MessageContent,
} from "@/components/organisms/Message/Message";
import type { TurnStats } from "../../../../helpers/convertChatSessionToUiMessages";
import type { SentFrom } from "../../../../sentFrom";
import { WorkCheckTool } from "../../../FeedbackPrompts/WorkCheckTool";
import {
  readFeedbackPrompt,
  WORK_CHECK_PART_TYPE,
} from "../../../FeedbackPrompts/helpers";
import type { ExpertIdentity } from "../../../../useExpertMap";
import { TurnStatsBar } from "../../../JobStatsBar/TurnStatsBar";
import { ScheduledChatNoticeCard } from "../../../ScheduledChatNoticeCard/ScheduledChatNoticeCard";
import { WorkCard } from "../../../WorkCard/WorkCard";
import { MessageFootersContext } from "../../MessageFootersContext";
import { ChainMessageParts } from "../ChainMessageParts";
import { MessageAttachments } from "../MessageAttachments";
import { MessagePartRenderer } from "../MessagePartRenderer";
import { ReportRow } from "../ReportRow";
import { SentFromBadge } from "../SentFromBadge";
import { UserMessageClamp } from "../UserMessageClamp";
import { AssistantRowActions } from "./components/AssistantRowActions";
import { UserRowActions } from "./components/UserRowActions";
import { getWorkspaceDownloadHref } from "@/services/org-team/workspace";
import {
  areMessageRowPropsEqual,
  getFeedbackCardTarget,
  getMessageContentClassName,
} from "./helpers";
import { useMessageRow } from "./useMessageRow";

type ChatMessage = UIMessage<unknown, UIDataTypes, UITools>;

/**
 * One transcript row. Memoised: while a reply streams only the row whose
 * props change re-renders, so every prop must keep its identity between
 * passes unless the row really changed. Pass row-specific values (`undefined`
 * or `null` on rows they don't apply to) rather than session-wide ones.
 */
interface Props {
  /** The rendered row: a message, or one segment of a turn split at a
   *  mid-turn follow-up. */
  message: ChatMessage;
  /** The row's key (`TranscriptRow.renderKey`), and the prefix of every key
   *  inside the row. It stays put when the message id changes, so the cards
   *  in a turn keep their state as the turn is saved. */
  renderKey: string;
  /** Last rendered row and an assistant one. Only this row gets `onRetry`
   *  and keeps its actions visible without hover. */
  isLastAssistant: boolean;
  /** Rendered from the newest message, an assistant one: only its cards
   *  can send. True for every row a mid-turn follow-up split it into, not
   *  just the last one. */
  isLatestAnswer: boolean;
  /** `isLastAssistant` while the chat status is streaming or submitted. */
  isCurrentlyStreaming: boolean;
  /** Assistant row that closes its turn: shows the stats bar and actions. */
  isLastInTurn: boolean;
  /** Last rendered row: only the latest turn's stats bar says how it ended. */
  isLatestTurn: boolean;
  /** The latest turn's stream has really ended (see TurnStatsBar). */
  isTurnSettled: boolean;
  /** The latest turn's stream is still settling (probe, reconnect, restore). */
  isTurnSettling?: boolean;
  /** This row's entry from the turn stats map. */
  turnStat?: TurnStats;
  /** The turn this row closes, for the stats bar. Only set when the bar
   *  shows (`isLastInTurn` and not streaming). Compared by elements. */
  turnMessages?: ChatMessage[];
  /** Live elapsed seconds; only the last row gets them. */
  elapsedSeconds?: number;
  /** Thinking indicator rendered at the bottom of the last assistant row. */
  indicator?: ReactNode;
  /** User row while the session is queued; the queue badge shows on the
   *  latest user message. */
  isSessionQueued: boolean;
  /** Session-level provenance, used only by the row that opened the thread. */
  sessionSentFrom: SentFrom | null;
  sessionID?: string | null;
  readOnly: boolean;
  compact: boolean;
  filePattern?: RegExp;
  /** Defaults to the workspace download in the chat's saved scope. */
  fileUrlBuilder?: (fileId: string) => string;
  organizationId?: string | null;
  teamId?: string | null;
  onRetry?: () => void;
  /** Whose name a work check on this row carries; set on the last row only. */
  expert?: ExpertIdentity | null;
  /** Whose chat a report row was sent to. */
  reportRecipient?: string | null;
  /** Who sent this user message, when it is someone else in a multiplayer
   *  chat. */
  authorLabel?: string | null;
}

// memo-boundary: a transcript row. The transcript re-renders on every
// streamed flush, and a settled row's props stay the same, so only the
// streaming row renders again.
export const MessageRow = memo(function MessageRow({
  message,
  renderKey,
  isLastAssistant,
  isLatestAnswer,
  isCurrentlyStreaming,
  isLastInTurn,
  isLatestTurn,
  isTurnSettled,
  isTurnSettling,
  turnStat,
  turnMessages,
  elapsedSeconds,
  indicator,
  isSessionQueued,
  sessionSentFrom,
  sessionID,
  readOnly,
  compact,
  filePattern,
  fileUrlBuilder,
  organizationId,
  teamId,
  onRetry,
  expert,
  reportRecipient = "Otto",
  authorLabel,
}: Props) {
  const {
    runMetadata,
    runPreview,
    notice,
    report,
    reportText,
    renderableParts,
    textParts,
    copyText,
    hasErrorMarker,
    fileParts,
    folderParts,
    compactionPhase,
    liveCompactionCallId,
    liveCompactionStats,
    sentFrom,
  } = useMessageRow({
    message,
    isCurrentlyStreaming,
    readOnly,
    sessionSentFrom,
  });
  const scopedFileUrlBuilder =
    fileUrlBuilder ??
    ((fileId: string) =>
      getWorkspaceDownloadHref(fileId, organizationId ?? null, teamId ?? null));
  const showsFooters = useContext(MessageFootersContext);

  // A run-post rides structured metadata — render a compact WorkCard
  // instead of the raw markdown wall (legacy posts have no metadata and
  // fall through to normal rendering).
  if (runMetadata) {
    return (
      <Message from={message.role} data-message-id={message.id} entrance="rise">
        <MessageContent className="group-[.is-assistant]:bg-transparent">
          <WorkCard metadata={runMetadata} preview={runPreview} />
        </MessageContent>
      </Message>
    );
  }

  // A scheduled chat whose run was skipped says why, with the fix on a
  // button. The model never reads this row back, and it is the owner's: a
  // shared copy of the chat leaves it out.
  if (notice) {
    if (readOnly) return null;
    return (
      <Message from={message.role} data-message-id={message.id} entrance="rise">
        <MessageContent className="group-[.is-assistant]:bg-transparent">
          <ScheduledChatNoticeCard notice={notice} sessionID={sessionID} />
        </MessageContent>
      </Message>
    );
  }

  // A report another chat left for Otto is never the user's words, so it
  // never takes their bubble.
  if (report) {
    return (
      <Message from="assistant" data-message-id={message.id} entrance="rise">
        <ReportRow
          report={report}
          content={reportText}
          readOnly={readOnly}
          recipient={reportRecipient}
        />
      </Message>
    );
  }

  const isAssistant = message.role === "assistant";
  const feedbackTarget = getFeedbackCardTarget({
    isLastAssistant,
    isCurrentlyStreaming,
    readOnly,
    sessionID,
    message,
    savedMessageId: turnStat?.savedMessageId,
  });
  const workCheckPart = feedbackTarget
    ? renderableParts.findLast(
        (part) =>
          part.type === WORK_CHECK_PART_TYPE &&
          readFeedbackPrompt(part as ToolUIPart) !== null,
      )
    : undefined;
  const showActions =
    showsFooters &&
    isLastInTurn &&
    !isCurrentlyStreaming &&
    textParts.length > 0 &&
    !hasErrorMarker;

  return (
    <Message from={message.role} data-message-id={message.id} entrance="rise">
      {authorLabel && !isAssistant && (
        <Text variant="small" weight="medium" tone="muted" align="right">
          {authorLabel}
        </Text>
      )}
      <MessageContent className={getMessageContentClassName(compact)}>
        {isAssistant ? (
          <ChainMessageParts
            parts={renderableParts}
            messageID={renderKey}
            isCurrentlyStreaming={isCurrentlyStreaming}
            canActOnCards={isLastAssistant && !isTurnSettling}
            isLatestAnswer={isLatestAnswer}
            onRetry={isLastAssistant ? onRetry : undefined}
            fileUrlBuilder={scopedFileUrlBuilder}
            readOnly={readOnly}
            compactionPhase={compactionPhase}
            liveCompactionCallId={liveCompactionCallId}
            liveCompactionStats={liveCompactionStats}
            feedbackTarget={feedbackTarget}
          />
        ) : (
          <UserMessageClamp
            trailing={sentFrom ? <SentFromBadge sentFrom={sentFrom} /> : null}
          >
            {renderableParts.map((part, i) => (
              <MessagePartRenderer
                key={`${renderKey}-${i}`}
                part={part}
                messageID={renderKey}
                partIndex={i}
                fileUrlBuilder={scopedFileUrlBuilder}
                readOnly={readOnly}
                compactionPhase={compactionPhase}
                liveCompactionCallId={liveCompactionCallId}
                liveCompactionStats={liveCompactionStats}
                isCurrentlyStreaming={isCurrentlyStreaming}
              />
            ))}
          </UserMessageClamp>
        )}
        {showsFooters && isLastInTurn && !isCurrentlyStreaming && (
          <TurnStatsBar
            turnMessages={turnMessages ?? [message]}
            elapsedSeconds={elapsedSeconds}
            stats={turnStat}
            isLatest={isLatestTurn}
            isSettled={isTurnSettled}
            isSettling={isTurnSettling}
          />
        )}
        {indicator}
      </MessageContent>
      {message.role === "user" && (
        <UserRowActions
          showQueueBadge={
            !readOnly && isSessionQueued && !!turnStat?.isLatestUserMessage
          }
          showCopy={showsFooters && textParts.length > 0}
          createdAt={turnStat?.createdAt}
          copyText={copyText}
          sessionID={sessionID}
        />
      )}
      {(fileParts.length > 0 || folderParts.length > 0) && (
        <MessageAttachments
          files={fileParts}
          folders={folderParts}
          isUser={message.role === "user"}
          filePattern={filePattern}
          fileUrlBuilder={scopedFileUrlBuilder}
          organizationId={organizationId}
          teamId={teamId}
          readOnly={readOnly}
        />
      )}
      {showActions && (
        <AssistantRowActions
          message={message}
          isLastAssistant={isLastAssistant}
          readOnly={readOnly}
          copyText={copyText}
          sessionID={sessionID}
          savedMessageId={turnStat?.savedMessageId}
        />
      )}
      {workCheckPart && feedbackTarget && (
        <WorkCheckTool
          part={workCheckPart as ToolUIPart}
          target={feedbackTarget}
          expert={expert}
        />
      )}
    </Message>
  );
}, areMessageRowPropsEqual);

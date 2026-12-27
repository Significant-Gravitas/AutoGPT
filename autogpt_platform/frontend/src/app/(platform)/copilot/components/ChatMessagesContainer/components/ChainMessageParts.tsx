import { isChainableToolPart, type MessagePart } from "../helpers";
import type { ToolUIPart } from "ai";
import { useContext, useMemo } from "react";
import { HeldOutcomesContext } from "../HeldOutcomesContext";
import { InterviewSurfaceContext } from "../InterviewSurfaceContext";
import {
  isInterviewLookupPart,
  isInterviewQuestionPart,
} from "../interviewLookups";
import { withHeldOutcome } from "../heldCallRows";
import { ExpertChangeGroup } from "../../ToolChain/ExpertCards";
import { buildChainSegments, type ChainSegment } from "../../ToolChain/helpers";
import { ToolChain } from "../../ToolChain/ToolChain";
import type {
  CompactionPhase,
  CompactionStats,
} from "../../CompactionCard/helpers";
import type { FeedbackCardTarget } from "../../FeedbackPrompts/helpers";
import { InterviewLookupRow } from "./InterviewLookupRow";
import { MessagePartRenderer } from "./MessagePartRenderer";

interface Props {
  parts: MessagePart[];
  /** Prefixes the keys of the parts. In the transcript it is the row's key
   *  (`TranscriptRow.renderKey`), which can still be the streamed message's
   *  id after the saved copy replaced it, so use it for keys only. */
  messageID: string;
  isCurrentlyStreaming: boolean;
  canActOnCards?: boolean;
  /** Rendered from the newest answer, any row of it. Its chains' cards can
   *  send, mid-turn included; an earlier answer's send nothing (see
   *  ToolChain). Required, so a new transcript view can't leave earlier
   *  answers able to send by leaving it out. */
  isLatestAnswer: boolean;
  onRetry?: () => void;
  fileUrlBuilder?: (fileId: string) => string;
  readOnly?: boolean;
  compactionPhase?: CompactionPhase | null;
  liveCompactionCallId?: string | null;
  liveCompactionStats?: CompactionStats;
  feedbackTarget?: FeedbackCardTarget | null;
}

export function ChainMessageParts({
  parts,
  messageID,
  isCurrentlyStreaming,
  canActOnCards,
  isLatestAnswer,
  onRetry,
  fileUrlBuilder,
  readOnly,
  compactionPhase,
  liveCompactionCallId,
  liveCompactionStats,
  feedbackTarget,
}: Props) {
  const outcomes = useContext(HeldOutcomesContext);
  const isInterview = useContext(InterviewSurfaceContext);
  // Kept per `parts` so each ToolChain gets the same `parts` array back and
  // its own row derivation stays memoised. A manual memo even with the
  // compiler on, which would rebuild this with the rows below whenever any
  // prop or the outcomes context changes.
  const segments = useMemo(() => {
    // Segments are keyed by where they sit among the parts the saved copy of
    // the turn also has (`leftOutOfSavedCopy`). Counting the others would
    // move the keys, and remount the cards, when the saved copy replaces the
    // streamed one. A place stays put while the turn streams, since parts
    // only ever come after it.
    const drawn = parts.filter((part) => !leftOutOfSavedCopy(part));
    return isInterview
      ? interviewSegments(drawn)
      : buildChainSegments(drawn, isChainableToolPart);
  }, [parts, isInterview]);
  const lastChainSegmentIndex = segments.findLastIndex(
    (segment) => segment.kind === "chain",
  );

  return segments.map((segment, segmentIndex) => {
    if (segment.kind === "lookup") {
      return (
        <InterviewLookupRow
          key={`${messageID}-lookup-${segment.index}`}
          part={segment.part}
        />
      );
    }
    if (segment.kind === "chain") {
      return (
        <ToolChain
          key={`${messageID}-chain-${segment.index}`}
          parts={segment.parts}
          isStreaming={
            isCurrentlyStreaming && segmentIndex === lastChainSegmentIndex
          }
          readOnly={readOnly}
          isLatestAnswer={isLatestAnswer}
        />
      );
    }
    // Outside the chain a part renders from its held call's outcome; chain rows
    // keep the stub, which applyHeldOutcome words.
    if (segment.kind === "experts") {
      return (
        <ExpertChangeGroup
          key={`${messageID}-experts-${segment.index}`}
          parts={
            segment.parts.map((part) =>
              withHeldOutcome(part, outcomes),
            ) as ToolUIPart[]
          }
          isCurrentlyStreaming={isCurrentlyStreaming}
          readOnly={readOnly}
        />
      );
    }
    return (
      <MessagePartRenderer
        key={`${messageID}-${segment.index}`}
        part={withHeldOutcome(segment.part, outcomes)}
        messageID={messageID}
        partIndex={segment.index}
        onRetry={onRetry}
        fileUrlBuilder={fileUrlBuilder}
        readOnly={readOnly}
        compactionPhase={compactionPhase}
        liveCompactionCallId={liveCompactionCallId}
        liveCompactionStats={liveCompactionStats}
        isCurrentlyStreaming={isCurrentlyStreaming}
        canActOnCards={canActOnCards}
        feedbackTarget={feedbackTarget}
      />
    );
  });
}

/** A part that draws nothing and that the saved copy of a turn does not
 *  have: the `step-start` a stream opens every step with, and text or
 *  reasoning that is only whitespace, for which
 *  `convertChatSessionToUiMessages` builds no part. */
function leftOutOfSavedCopy(part: MessagePart): boolean {
  if (part.type === "step-start") return true;
  return (
    (part.type === "text" || part.type === "reasoning") && !part.text.trim()
  );
}

type InterviewSegment =
  | ChainSegment
  | { kind: "lookup"; part: MessagePart; index: number };

// An interview's message, in the order it was written: every text part on
// its own, each lookup as its own plain line, and back-to-back question
// cards as one chain. No other tool call shows, and no reasoning.
function interviewSegments(parts: MessagePart[]) {
  const segments: InterviewSegment[] = [];
  parts.forEach((part, index) => {
    if (part.type === "step-start" || part.type === "reasoning") return;
    if (isInterviewLookupPart(part)) {
      segments.push({ kind: "lookup", part, index });
      return;
    }
    if (isInterviewQuestionPart(part)) {
      const last = segments.at(-1);
      if (last?.kind === "chain") last.parts.push(part);
      else segments.push({ kind: "chain", parts: [part], index });
      return;
    }
    if (part.type.startsWith("tool-")) return;
    segments.push({ kind: "part", part, index });
  });
  return segments;
}

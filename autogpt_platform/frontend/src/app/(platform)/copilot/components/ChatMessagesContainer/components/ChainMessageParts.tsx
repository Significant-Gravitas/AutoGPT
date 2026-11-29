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
import type { FeedbackCardTarget } from "../../../tools/FeedbackPrompts/helpers";
import { InterviewLookupRow } from "./InterviewLookupRow";
import { MessagePartRenderer } from "./MessagePartRenderer";

interface Props {
  parts: MessagePart[];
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
  const segments = useMemo(
    () => buildChainSegments(parts, isChainableToolPart),
    [parts],
  );
  const lastChainSegmentIndex = segments.findLastIndex(
    (segment) => segment.kind === "chain",
  );

  return segments.map((segment, segmentIndex) => {
    if (segment.kind === "chain" && isInterview) {
      return (
        <InterviewChain
          key={`${messageID}-chain-${segment.index}`}
          parts={segment.parts}
          messageID={messageID}
          isStreaming={
            isCurrentlyStreaming && segmentIndex === lastChainSegmentIndex
          }
          readOnly={readOnly}
          isLatestAnswer={isLatestAnswer}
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
    if (isInterview && !isShownInInterview(segment)) return null;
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

interface InterviewChainProps {
  parts: MessagePart[];
  messageID: string;
  isStreaming: boolean;
  readOnly?: boolean;
  isLatestAnswer: boolean;
}

// An interview's chain: each lookup as its own plain line, and its question
// cards as a chain of their own. No other tool call shows.
function InterviewChain({
  parts,
  messageID,
  isStreaming,
  readOnly,
  isLatestAnswer,
}: InterviewChainProps) {
  const runs = splitLookups(parts);
  return runs.map((run, index) =>
    run.kind === "lookup" ? (
      <InterviewLookupRow
        key={`${messageID}-lookup-${index}`}
        part={run.part}
      />
    ) : (
      <ToolChain
        key={`${messageID}-chain-run-${index}`}
        parts={run.parts}
        isStreaming={isStreaming && index === runs.length - 1}
        readOnly={readOnly}
        isLatestAnswer={isLatestAnswer}
      />
    ),
  );
}

type ChainRun =
  | { kind: "lookup"; part: MessagePart }
  | { kind: "chain"; parts: MessagePart[] };

function splitLookups(parts: MessagePart[]) {
  const runs: ChainRun[] = [];
  for (const part of parts) {
    if (isInterviewLookupPart(part)) {
      runs.push({ kind: "lookup", part });
      continue;
    }
    if (part.type.startsWith("tool-") && !isInterviewQuestionPart(part)) {
      continue;
    }
    const last = runs.at(-1);
    if (last?.kind === "chain") last.parts.push(part);
    else runs.push({ kind: "chain", parts: [part] });
  }
  return runs;
}

function isShownInInterview(segment: ChainSegment) {
  if (segment.kind !== "part") return false;
  const { part } = segment;
  return !part.type.startsWith("tool-") || isInterviewQuestionPart(part);
}

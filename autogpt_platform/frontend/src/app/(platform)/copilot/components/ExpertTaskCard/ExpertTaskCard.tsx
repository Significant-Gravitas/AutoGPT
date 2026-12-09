"use client";

import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import { DecidedSummary } from "./components/DecidedSummary/DecidedSummary";
import { LeaveLine } from "./components/LeaveLine/LeaveLine";
import { LiveLine } from "./components/LiveLine/LiveLine";
import { NextStepRow } from "./components/NextStepRow/NextStepRow";
import { StatusMark } from "./components/StatusMark/StatusMark";
import { StepList } from "./components/StepList/StepList";
import { TaskHeader } from "./components/TaskHeader/TaskHeader";
import { TaskMenu } from "./components/TaskMenu/TaskMenu";
import { TaskResult } from "./components/TaskResult/TaskResult";
import { TaskStatus } from "./components/TaskStatus/TaskStatus";
import type {
  ExpertTaskCancelReason,
  ExpertTaskDecision,
  ExpertTaskMove,
  ExpertTaskNextStep,
  ExpertTaskPerson,
  ExpertTaskResult,
  ExpertTaskStatus,
  ExpertTaskStep,
} from "./helpers";
import { useExpertTaskCard } from "./useExpertTaskCard";

export interface ExpertTaskCardProps {
  title: string;
  /** Who has the task; `null` is Otto. */
  expert: ExpertTaskPerson | null;
  status: ExpertTaskStatus;
  /** A turn works on it right now. A working task between turns waits for
   *  the person, so it neither pulses nor tells them they can leave.
   *  Defaults to whether the status is working. */
  isLive?: boolean;
  /** The server says Otto's task email can reach the person when it is
   *  ready; otherwise the card points to Home. */
  emailOn?: boolean;
  /** The record's steps with the running turn's ticks already merged in. */
  steps: ExpertTaskStep[];
  /** Where things stand, e.g. "Reading the 8 requests". */
  currentLine?: string | null;
  /** The approval card or question the customer answers while it needs them. */
  ask?: ReactNode;
  /** What came of the answer, shown once the customer has answered. */
  decided?: ExpertTaskDecision | null;
  result?: ExpertTaskResult | null;
  nextStep?: ExpertTaskNextStep | null;
  stuckReason?: string | null;
  cancelReason?: ExpertTaskCancelReason;
  /** Who has it now, once it was given to someone else. */
  movedTo?: ExpertTaskMove | null;
  /** When a scheduled task runs next, e.g. "Dec 8, 9:00 AM". */
  nextRun?: string | null;
  /** Who else the task can go to; empty hides "Give it to someone else". */
  teammates?: ExpertTaskPerson[];
  defaultStepsOpen?: boolean;
  /** The answer to the next step on its way, if one is. */
  answeringNextStep?: "accept" | "decline" | null;
  isTracking?: boolean;
  /** "Try again" is on its way. */
  isRetrying?: boolean;
  onRetry?: () => void;
  /** Track the chat again, after tracking stopped. */
  onTrack?: () => void;
  onAcceptNextStep?: () => void;
  onDeclineNextStep?: () => void;
  onOpenFile?: (fileId: string) => void;
  onReassign?: (expertId: string) => void;
  onStopTracking?: () => void;
  /** DOM id, so a quoted reply can jump here. */
  id?: string;
  className?: string;
}

/** A task in the chat of the Expert doing it: who has it, where it stands,
 *  what it needs, and what came of it. */
export function ExpertTaskCard({
  title,
  expert,
  status,
  isLive,
  emailOn = false,
  steps,
  currentLine,
  ask,
  decided,
  result,
  nextStep,
  stuckReason,
  cancelReason,
  movedTo,
  nextRun,
  teammates = [],
  defaultStepsOpen,
  answeringNextStep = null,
  isTracking,
  isRetrying,
  onRetry,
  onTrack,
  onAcceptNextStep,
  onDeclineNextStep,
  onOpenFile,
  onReassign,
  onStopTracking,
  id,
  className,
}: ExpertTaskCardProps) {
  const card = useExpertTaskCard({
    status,
    isLive: isLive ?? status === "working",
    expert,
    stepCount: steps.length,
    currentLine,
    hasAsk: Boolean(ask),
    nextStep,
    teammates,
    defaultStepsOpen,
    onReassign,
    onStopTracking,
  });

  return (
    <article
      id={id}
      aria-labelledby={card.titleId}
      data-testid="expert-task-card"
      data-status={status}
      className={cn(
        "flex w-full max-w-xl flex-col gap-4 rounded-2xl bg-surface p-4 smooth-shadow-ring-sm focus-visible:outline-none",
        className,
      )}
    >
      <TaskHeader
        titleId={card.titleId}
        title={title}
        expert={expert}
        status={<StatusMark status={status} live={card.isRunning} />}
        actions={
          card.showMenu ? (
            <TaskMenu
              teammates={teammates}
              onReassign={onReassign}
              onStopTracking={onStopTracking}
            />
          ) : null
        }
      />
      <TaskStatus
        status={status}
        expertName={card.expertName}
        cancelReason={cancelReason}
        stuckReason={stuckReason}
        onRetry={onRetry}
        isRetrying={isRetrying}
        nextRun={nextRun}
        movedTo={movedTo}
        onTrack={onTrack}
        isTracking={isTracking}
      />
      {card.liveLine ? (
        <LiveLine
          text={card.liveLine}
          tone={status === "needs_you" ? "waiting" : "working"}
          still={!card.isRunning}
        />
      ) : null}
      {card.showAsk ? <div data-slot="expert-task-ask">{ask}</div> : null}
      {status === "done" && result ? (
        <TaskResult result={result} onOpenFile={onOpenFile}>
          {decided ? <DecidedSummary decision={decided} /> : null}
        </TaskResult>
      ) : decided ? (
        <DecidedSummary decision={decided} />
      ) : null}
      {card.showLeaveLine ? <LeaveLine emailOn={emailOn} /> : null}
      <StepList
        expert={expert}
        steps={steps}
        status={status}
        still={!card.isRunning}
        defaultOpen={card.stepsOpenByDefault}
      />
      {card.showNextStep && nextStep ? (
        <div data-testid="expert-task-next-step" className="@container">
          <NextStepRow
            ask={nextStep.ask}
            button={nextStep.button}
            busy={answeringNextStep}
            onAccept={onAcceptNextStep}
            onDecline={onDeclineNextStep}
          />
        </div>
      ) : null}
    </article>
  );
}

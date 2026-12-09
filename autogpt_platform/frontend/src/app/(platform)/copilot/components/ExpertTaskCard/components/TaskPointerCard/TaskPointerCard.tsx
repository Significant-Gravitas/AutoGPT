"use client";

import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { useId } from "react";
import {
  isOpenStatus,
  personName,
  type ExpertTaskCancelReason,
  type ExpertTaskPerson,
  type ExpertTaskStatus,
} from "../../helpers";
import { LiveLine } from "../LiveLine/LiveLine";
import { StatusMark } from "../StatusMark/StatusMark";
import { TaskHeader } from "../TaskHeader/TaskHeader";
import { TaskStatus } from "../TaskStatus/TaskStatus";
import { PointerActions } from "./PointerActions";

export interface TaskPointerCardProps {
  title: string;
  /** The Expert whose chat the task runs in; `null` is Otto. */
  expert: ExpertTaskPerson | null;
  status: ExpertTaskStatus;
  /** Where things stand, e.g. "Reading the 8 requests". */
  currentLine?: string | null;
  /** Once it is done: what came of it, in a line. */
  resultLine?: string | null;
  stuckReason?: string | null;
  cancelReason?: ExpertTaskCancelReason;
  /** Link to the Expert's chat. */
  chatHref: string;
  /** The Expert's chat runs a turn now, so a working task's dot pulses. */
  isLive?: boolean;
  teammates?: ExpertTaskPerson[];
  onReassign?: (expertId: string) => void;
  onStopTracking?: () => void;
  /** Track the task's chat again, from here; offered once tracking stopped. */
  onTrack?: () => void;
  isTracking?: boolean;
  id?: string;
  className?: string;
}

/** In the chat that handed the work over: who has it, where it stands, and
 *  the way to their chat. Only facts here; the Expert speaks in its own chat. */
export function TaskPointerCard({
  title,
  expert,
  status,
  currentLine,
  resultLine,
  stuckReason,
  cancelReason,
  chatHref,
  isLive = false,
  teammates = [],
  onReassign,
  onStopTracking,
  onTrack,
  isTracking,
  id,
  className,
}: TaskPointerCardProps) {
  const titleId = useId();
  const isOpen = isOpenStatus(status);
  const name = personName(expert);
  const showLine = Boolean(currentLine) && isOpen && status !== "stuck";
  const isRunning = isLive && status === "working";

  return (
    <article
      id={id}
      aria-labelledby={titleId}
      data-testid="task-pointer-card"
      data-status={status}
      className={cn(
        "flex w-full max-w-xl flex-col gap-3 rounded-2xl bg-surface p-4 smooth-shadow-ring-sm focus-visible:outline-none",
        className,
      )}
    >
      <TaskHeader
        titleId={titleId}
        title={title}
        expert={expert}
        status={<StatusMark status={status} live={isRunning} />}
      />
      <TaskStatus
        status={status}
        expertName={name}
        cancelReason={cancelReason}
        stuckReason={stuckReason}
        elsewhere
        onTrack={onTrack}
        isTracking={isTracking}
      />
      {showLine && currentLine ? (
        <LiveLine
          text={currentLine}
          tone={status === "needs_you" ? "waiting" : "working"}
          still={!isRunning}
        />
      ) : null}
      {status === "done" && resultLine ? (
        <Text variant="body-md" tone="primary" className="break-words">
          {resultLine}
        </Text>
      ) : null}
      <div className="flex flex-col gap-1.5 border-t border-separator pt-2.5">
        <Text variant="body" tone="secondary">
          {status === "done"
            ? `The result is in ${name}'s chat.`
            : `It runs in ${name}'s chat.`}
        </Text>
        <PointerActions
          expertName={name}
          chatHref={chatHref}
          showQuietActions={isOpen}
          teammates={teammates}
          onReassign={onReassign}
          onStopTracking={onStopTracking}
        />
      </div>
    </article>
  );
}

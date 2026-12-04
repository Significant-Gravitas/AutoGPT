"use client";

import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { useId } from "react";
import {
  isOpenStatus,
  type ExpertTaskCancelReason,
  type ExpertTaskPerson,
  type ExpertTaskStatus,
} from "../../helpers";
import { LiveLine } from "../LiveLine/LiveLine";
import { TaskHeader } from "../TaskHeader/TaskHeader";
import { TaskStatus } from "../TaskStatus/TaskStatus";
import { PointerActions } from "./PointerActions";

export interface TaskPointerCardProps {
  title: string;
  /** The Expert whose chat the task runs in. */
  expert: ExpertTaskPerson;
  status: ExpertTaskStatus;
  /** Where things stand, e.g. "Reading the 8 requests". */
  currentLine?: string | null;
  stuckReason?: string | null;
  cancelReason?: ExpertTaskCancelReason;
  /** Link to the Expert's chat; without it the button only calls onOpenChat. */
  chatHref?: string;
  teammates?: ExpertTaskPerson[];
  onOpenChat?: () => void;
  onReassign?: (expertId: string) => void;
  onStopTracking?: () => void;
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
  stuckReason,
  cancelReason,
  chatHref,
  teammates = [],
  onOpenChat,
  onReassign,
  onStopTracking,
  id,
  className,
}: TaskPointerCardProps) {
  const titleId = useId();
  const isOpen = isOpenStatus(status);
  const showLine = Boolean(currentLine) && isOpen && status !== "stuck";

  return (
    <article
      id={id}
      aria-labelledby={titleId}
      data-testid="task-pointer-card"
      data-status={status}
      className={cn(
        "flex w-full max-w-lg flex-col gap-3 rounded-2xl bg-surface p-4 smooth-shadow-ring-sm",
        className,
      )}
    >
      <TaskHeader titleId={titleId} title={title} expert={expert} />
      {showLine && currentLine ? (
        <LiveLine
          text={currentLine}
          tone={status === "needs_you" ? "waiting" : "working"}
        />
      ) : null}
      <TaskStatus
        status={status}
        expertName={expert.name}
        cancelReason={cancelReason}
        stuckReason={stuckReason}
        elsewhere
      />
      <div className="flex flex-col gap-1.5 border-t border-separator pt-2.5">
        <Text variant="body" tone="muted">
          It runs in {expert.name}&apos;s chat.
        </Text>
        <PointerActions
          expertName={expert.name}
          chatHref={chatHref}
          showQuietActions={isOpen}
          teammates={teammates}
          onOpenChat={onOpenChat}
          onReassign={onReassign}
          onStopTracking={onStopTracking}
        />
      </div>
    </article>
  );
}

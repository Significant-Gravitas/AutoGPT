"use client";

import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { TaskStatusDot } from "../TaskStatusDot/TaskStatusDot";
import { useTaskChip } from "./useTaskChip";

interface Props {
  sessionId: string;
  /** The files and integrations tab joins the message box below lg: the
   *  chip leaves room under it for the tab, which is pulled up into it. */
  withTab?: boolean;
}

/** Above the message box with tasks on: the chat's newest open task and its
 *  count, in its card's words. Picking it goes to the card, the chat's one
 *  place for the task's progress. No open task, no chip. */
export function TaskChip({ sessionId, withTab = false }: Props) {
  const { chip, handleJump } = useTaskChip(sessionId);
  if (!chip) return null;
  return (
    <div className={cn("flex justify-center pb-2", withTab && "max-lg:pb-12")}>
      <button
        type="button"
        data-testid="task-chip"
        onClick={handleJump}
        className="inline-flex max-w-full min-w-0 items-center gap-2 rounded-pill border border-border-base bg-surface px-3 py-1 transition-colors duration-fast ease-out hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 focus-visible:ring-offset-surface focus-visible:outline-none motion-reduce:transition-none"
      >
        <TaskStatusDot tone={chip.tone} place="line" live={chip.live} />
        <span className="sr-only">{chip.label}. Go to its card.</span>
        <span aria-hidden className="flex min-w-0 items-center gap-1.5">
          {chip.lead ? (
            <>
              <Text
                as="span"
                variant="small"
                weight="medium"
                tone="primary"
                className="shrink-0 whitespace-nowrap"
              >
                {chip.lead}
              </Text>
              <Text as="span" variant="small" tone="muted">
                ·
              </Text>
            </>
          ) : null}
          <Text as="span" variant="small" tone="secondary" className="truncate">
            {chip.title}
          </Text>
        </span>
      </button>
    </div>
  );
}

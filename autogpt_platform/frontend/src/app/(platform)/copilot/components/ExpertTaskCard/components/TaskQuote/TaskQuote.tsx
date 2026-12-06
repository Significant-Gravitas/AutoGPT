"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { ReplyIcon } from "@hugeicons/core-free-icons";

export interface TaskQuoteProps {
  /** The task's title: quoted when the task did not start from a message. */
  title: string;
  /** The customer's message that started the task, if one did. */
  startText?: string | null;
  /** Scroll to where the task started and its card. */
  onJump: () => void;
  className?: string;
}

/** The small quote above an Expert's update: where the task started.
 *  Picking it jumps there. */
export function TaskQuote({
  title,
  startText,
  onJump,
  className,
}: TaskQuoteProps) {
  const quoted = startText?.trim() || null;
  const text = quoted ?? title;
  const label = quoted
    ? `Jump to where this task started: ${quoted}`
    : `Jump to the task: ${title}`;

  return (
    <button
      type="button"
      onClick={onJump}
      aria-label={label}
      data-testid="task-quote"
      className={cn(
        "flex w-full max-w-xl flex-col gap-0.5 rounded-lg border-l-2 border-border-strong bg-surface-hover px-2.5 py-1.5 text-left transition-colors duration-fast ease-out hover:bg-surface-active focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 focus-visible:ring-offset-surface focus-visible:outline-none motion-reduce:transition-none",
        className,
      )}
    >
      <span className="flex items-center gap-1.5">
        <Icon icon={ReplyIcon} size={13} tone="muted" aria-hidden="true" />
        <Text as="span" variant="small" weight="semibold" tone="muted">
          {quoted ? "You" : "Task"}
        </Text>
      </span>
      <Text
        as="span"
        variant="body-sm"
        tone="secondary"
        className="line-clamp-2 break-words"
      >
        {text}
      </Text>
    </button>
  );
}

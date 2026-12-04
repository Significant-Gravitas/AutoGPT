"use client";

import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ApprovalQueue } from "../../../ApprovalQueue/ApprovalQueue";
import { useTaskAskSlot } from "./useTaskAskSlot";

interface Props {
  view: TaskView;
}

/** What the task waits on, in the card: its approval cards in the chat's
 *  own queue, with "always allow" and "let Otto judge" as everywhere. */
export function TaskAskSlot({ view }: Props) {
  const slot = useTaskAskSlot(view);
  const name = view.expert?.name || "Otto";

  if (slot.isError && slot.items.length === 0) {
    return (
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-xl border border-border-base px-4 py-3">
        <Text variant="body" tone="secondary">
          Couldn&apos;t load what this task needs from you.
        </Text>
        <Button variant="secondary" size="small" onClick={slot.retry}>
          Try again
        </Button>
      </div>
    );
  }
  if (slot.isLoading && slot.items.length === 0) {
    return (
      <div
        role="status"
        aria-label="Loading what this task needs from you"
        className="flex flex-col gap-2 rounded-xl border border-border-base p-4"
      >
        <Skeleton className="h-4 w-2/3" />
        <Skeleton className="h-8 w-1/3 rounded-pill" />
      </div>
    );
  }
  if (slot.items.length === 0 && slot.answered.length === 0) {
    return (
      <Text variant="body" tone="muted" className="mx-1">
        Already answered. {name} picks it up from here.
      </Text>
    );
  }
  return (
    <ApprovalQueue
      items={slot.items}
      reviews={slot.reviews}
      answered={slot.answered}
      expertName={view.expert?.name ?? null}
      expert={slot.expert}
      onAnswered={slot.onAnswered}
      onContinued={slot.onContinued}
    />
  );
}

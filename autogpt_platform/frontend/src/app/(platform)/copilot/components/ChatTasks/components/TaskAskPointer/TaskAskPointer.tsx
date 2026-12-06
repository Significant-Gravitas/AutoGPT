"use client";

import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { ArrowUp02Icon } from "@hugeicons/core-free-icons";
import { offersNextStep } from "../../asks";

interface Props {
  view: TaskView;
  onJump: () => void;
}

/** At the end of the chat, for a task card higher up that waits for an
 *  answer: what it waits on, and the way up to it. */
export function TaskAskPointer({ view, onJump }: Props) {
  const name = view.expert?.name || AUTOPILOT_NAME;
  return (
    <div
      data-testid="task-ask-pointer"
      className="flex flex-col gap-2 rounded-xl border border-border-base bg-surface px-4 py-3 sm:flex-row sm:items-center sm:gap-3"
    >
      <Text variant="body" tone="secondary" className="min-w-0 flex-1">
        {offersNextStep(view)
          ? `${name} offers a next step for `
          : `${name} needs your OK on `}
        <Text as="span" variant="body" weight="medium" tone="primary">
          {view.title}
        </Text>
        .
      </Text>
      <div>
        <Button
          variant="secondary"
          size="small"
          leadingIcon={ArrowUp02Icon}
          onClick={onJump}
        >
          Go to the task
        </Button>
      </div>
    </div>
  );
}

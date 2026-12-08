"use client";

import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { ArrowUp02Icon } from "@hugeicons/core-free-icons";
import { LeaveLine } from "../../../ExpertTaskCard/components/LeaveLine/LeaveLine";
import { pointerKind } from "../../asks";
import { closeSentence } from "../../helpers";
import { useSeenWhenShown } from "../../useSeenWhenShown";
import { bareTitle, filesReady, pointerLead } from "./helpers";

interface Props {
  view: TaskView;
  /** The chat runs a turn now: an open task is being worked on. */
  chatRunning: boolean;
  /** Otto's task email can reach the person, for the leave line. */
  emailReachable: boolean;
  /** The task finished and its result has not been seen yet. */
  isUnseen?: boolean;
  /** Called once when the pointer to an unseen result is on screen. */
  onSeen?: () => void;
  onJump: () => void;
}

/** At the end of the chat, for a task whose card is higher up or on a page
 *  not loaded yet: where it stands, what it asks, and the way up to it. */
export function TaskAskPointer({
  view,
  chatRunning,
  emailReachable,
  isUnseen = false,
  onSeen,
  onJump,
}: Props) {
  const name = view.expert?.name || AUTOPILOT_NAME;
  const kind = pointerKind(view, chatRunning);
  const title = bareTitle(view.title);
  const ask = kind === "offer" ? (view.next_step?.ask.trim() ?? "") : "";
  const isFinished = kind === "offer" || kind === "finished";
  const seenRef = useSeenWhenShown(
    isFinished && isUnseen && Boolean(onSeen),
    () => onSeen?.(),
  );
  return (
    <div
      ref={seenRef}
      data-testid="task-ask-pointer"
      data-kind={kind}
      className="flex flex-col gap-3 rounded-xl border border-border-base bg-surface px-4 py-3"
    >
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:gap-3">
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <Text variant="body" tone="secondary" className="break-words">
            {pointerLead(kind, name)}
            <Text as="span" variant="body" weight="medium" tone="primary">
              {`“${title}”`}
            </Text>
            {closeSentence(title)}
            {isFinished ? filesReady(view.result?.files ?? []) : null}
          </Text>
          {ask ? (
            <Text variant="body" tone="secondary" className="break-words">
              {`${name} asks: ${ask}${closeSentence(ask)}`}
            </Text>
          ) : null}
        </div>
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
      {kind === "working" ? <LeaveLine emailOn={emailReachable} /> : null}
    </div>
  );
}

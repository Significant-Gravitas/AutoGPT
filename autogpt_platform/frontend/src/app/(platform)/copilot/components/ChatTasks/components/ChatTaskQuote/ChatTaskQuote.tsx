"use client";

import { TaskQuote } from "../../../ExpertTaskCard/components/TaskQuote/TaskQuote";
import { useChatTasks } from "../../ChatTasksContext";
import type { TaskQuoteInfo } from "../../quotes";

interface Props {
  quote: TaskQuoteInfo;
}

/** Above an Expert's update: the message where its task started, or the
 *  task's title. Picking it scrolls there, paging older messages in. */
export function ChatTaskQuote({ quote }: Props) {
  const tasks = useChatTasks();
  const toStart =
    quote.task.start_sequence != null || Boolean(quote.task.start_message_id);
  return (
    <TaskQuote
      title={quote.task.title}
      startText={quote.startText}
      onJump={() => tasks?.jump(quote.task, toStart)}
      className={tasks?.compact ? "mb-1.5" : "mb-2"}
    />
  );
}

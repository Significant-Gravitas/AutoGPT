import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useEffect, useState } from "react";
import { getLatestTaskList } from "../TaskProgressBar/helpers";
import { isClosedTask } from "./helpers";
import type { ChatRow } from "./rowFacts";
import { KEEPER_FOLLOW_MS } from "./useChatTasksQuery";

interface TurnEnd {
  taskId: string;
  /** The record as it was when the turn ended. */
  recordAt: number;
}

interface Args {
  tasks: TaskView[];
  chatRunning: boolean;
  /** The chat's last message, whole: the latest turn's reply. */
  lastMessage: ChatRow | undefined;
}

/** The latest turn's to-do list, for the newest open task: the ticks the
 *  card lays over its record. Kept after the turn ends until the keeper
 *  has written the record (or stopped trying), so no step goes back. */
export function useLiveTodos({ tasks, chatRunning, lastMessage }: Args) {
  const newest = tasks.filter((view) => !isClosedTask(view)).at(-1);
  const [wasRunning, setWasRunning] = useState(chatRunning);
  const [ended, setEnded] = useState<TurnEnd | null>(null);
  if (wasRunning !== chatRunning) {
    setWasRunning(chatRunning);
    setEnded(
      !chatRunning && newest
        ? { taskId: newest.id, recordAt: stamp(newest) }
        : null,
    );
  }

  useEffect(() => {
    if (!ended) return;
    const timer = setTimeout(() => setEnded(null), KEEPER_FOLLOW_MS);
    return () => clearTimeout(timer);
  }, [ended]);

  const held = ended
    ? tasks.find(
        (view) => view.id === ended.taskId && stamp(view) === ended.recordAt,
      )
    : undefined;
  const task = chatRunning ? newest : held;
  if (!task || lastMessage?.role !== "assistant") return null;
  const todos = getLatestTaskList([lastMessage]);
  return todos.length > 0 ? { taskId: task.id, todos } : null;
}

function stamp(view: TaskView) {
  return new Date(view.updated_at).getTime();
}

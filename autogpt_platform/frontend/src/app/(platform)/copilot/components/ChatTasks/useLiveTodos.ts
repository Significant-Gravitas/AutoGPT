import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useEffect, useState } from "react";
import { getLatestTaskList, type TodoItem } from "../TaskProgressBar/helpers";
import { isClosedTask } from "./helpers";
import type { ChatRow } from "./rowFacts";
import { KEEPER_FOLLOW_MS } from "./useChatTasksQuery";

interface Held {
  taskId: string;
  /** The record as it was when the latest turn ended. */
  recordAt: number;
  /** Where the turns since the keeper last wrote left the list. */
  todos: TodoItem[];
}

interface Args {
  tasks: TaskView[];
  chatRunning: boolean;
  /** The chat's last message, whole: the latest turn's reply. */
  lastMessage: ChatRow | undefined;
}

const PROGRESS: Record<TodoItem["status"], number> = {
  pending: 0,
  in_progress: 1,
  completed: 2,
};

/** The latest turn's to-do list, for the newest open task: the ticks the
 *  card lays over its record. What a turn ends with is held, through the
 *  next turn too, until the keeper has written the record (or stopped
 *  trying), and a later list only moves it on, so no step goes back. */
export function useLiveTodos({ tasks, chatRunning, lastMessage }: Args) {
  const newest = tasks.filter((view) => !isClosedTask(view)).at(-1);
  const [wasRunning, setWasRunning] = useState(chatRunning);
  const [held, setHeld] = useState<Held | null>(null);
  const kept =
    held &&
    tasks.some(
      (view) => view.id === held.taskId && stamp(view) === held.recordAt,
    )
      ? held
      : null;
  const turn =
    lastMessage?.role === "assistant" ? getLatestTaskList([lastMessage]) : [];
  const carried = newest && kept?.taskId === newest.id ? kept.todos : [];
  const current = newest ? moveOn(carried, turn) : [];

  if (wasRunning !== chatRunning) {
    setWasRunning(chatRunning);
    if (!chatRunning)
      setHeld(
        newest && current.length > 0
          ? { taskId: newest.id, recordAt: stamp(newest), todos: current }
          : kept,
      );
  }

  useEffect(() => {
    if (!held) return;
    const timer = setTimeout(() => setHeld(null), KEEPER_FOLLOW_MS);
    return () => clearTimeout(timer);
  }, [held]);

  if (chatRunning && newest && current.length > 0)
    return { taskId: newest.id, todos: current };
  return kept ? { taskId: kept.taskId, todos: kept.todos } : null;
}

/** The later list, with no step behind where the earlier one had it. */
function moveOn(earlier: TodoItem[], later: TodoItem[]): TodoItem[] {
  if (later.length === 0) return earlier;
  return later.map((item) => {
    const before = earlier.find(
      (prev) => prev.content.trim() === item.content.trim(),
    );
    return before && PROGRESS[before.status] > PROGRESS[item.status]
      ? { ...item, status: before.status }
      : item;
  });
}

function stamp(view: TaskView) {
  return new Date(view.updated_at).getTime();
}

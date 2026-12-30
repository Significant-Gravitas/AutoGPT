import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useEffect } from "react";
import { useTaskChipStore, type TaskChipFacts } from "./taskChipStore";

interface Args {
  enabled: boolean;
  /** A side panel's chat has no composer chip; it never writes over the
   *  main chat's. */
  compact: boolean;
  sessionId: string;
  chip: TaskChipFacts | null;
  tasks: TaskView[];
  jump: (view: TaskView, toStart: boolean) => void;
}

/** Hands the chat's chip to its composer, and takes a pick of the chip back
 *  as a jump to the task's card (paging older messages in when the card is
 *  not loaded). A store request, not the `#task-` hash: picking the same
 *  chip twice still jumps. */
export function useTaskChipLink({
  enabled,
  compact,
  sessionId,
  chip,
  tasks,
  jump,
}: Args) {
  const show = useTaskChipStore((state) => state.show);
  const asked = useTaskChipStore((state) => state.jumpAsked);
  const takeJump = useTaskChipStore((state) => state.takeJump);
  const publishes = enabled && !compact && Boolean(sessionId);
  const taskId = chip?.taskId ?? null;
  const lead = chip?.lead ?? null;
  const title = chip?.title ?? "";
  const label = chip?.label ?? "";
  const tone = chip?.tone ?? "quiet";
  const live = chip?.live ?? false;

  useEffect(() => {
    if (!publishes) return;
    show(sessionId, taskId ? { taskId, lead, title, label, tone, live } : null);
    return () => show(sessionId, null);
  }, [publishes, show, sessionId, taskId, lead, title, label, tone, live]);

  useEffect(() => {
    if (!publishes || !asked || asked.sessionId !== sessionId) return;
    takeJump();
    const view = tasks.find((task) => task.id === asked.taskId);
    if (view) jump(view, false);
  }, [publishes, asked, sessionId, takeJump, tasks, jump]);
}

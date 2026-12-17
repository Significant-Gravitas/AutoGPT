import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useEffect, useRef, useState } from "react";

const HASH_RE = /^#task-(.+)$/;

interface Args {
  enabled: boolean;
  sessionId: string;
  isLoaded: boolean;
  views: TaskView[];
  jump: (view: TaskView, toStart: boolean) => void;
}

/** `/home?sessionId=<chat>#task-<id>`, as Home and the chat's own cards
 *  link a task (Otto's email links `/copilot?…`, which a page load sends
 *  here with the mark kept): once the chat's tasks are in, scroll to that
 *  card, once. Returns the task still being waited for, so the chat can
 *  show it loading. */
export function useTaskHash({
  enabled,
  sessionId,
  isLoaded,
  views,
  jump,
}: Args) {
  const [taskId, setTaskId] = useState<string | null>(null);
  const handled = useRef<string | null>(null);

  useEffect(() => {
    if (!enabled) return;
    function read() {
      setTaskId(readTaskHash());
      handled.current = null;
    }
    read();
    window.addEventListener("hashchange", read);
    return () => window.removeEventListener("hashchange", read);
  }, [enabled, sessionId]);

  useEffect(() => {
    if (!taskId || !isLoaded || handled.current === taskId) return;
    const view = views.find((candidate) => candidate.id === taskId);
    if (!view) {
      handled.current = taskId;
      return;
    }
    // A frame on, so the chat has settled at its end before it moves.
    const frame = requestAnimationFrame(() => {
      handled.current = taskId;
      jump(view, false);
    });
    return () => cancelAnimationFrame(frame);
  }, [taskId, isLoaded, views, jump]);

  return taskId && !isLoaded ? taskId : null;
}

function readTaskHash() {
  if (typeof window === "undefined") return null;
  const match = HASH_RE.exec(window.location.hash);
  return match ? decodeURIComponent(match[1]) : null;
}

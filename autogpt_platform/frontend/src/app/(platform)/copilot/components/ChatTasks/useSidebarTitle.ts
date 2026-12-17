import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { type QueryClient, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { hasGroupedSessionTitle } from "../../sessionGroups";
import {
  flattenSessions,
  SESSION_LIST_QUERY_KEY,
  type SessionListInfiniteData,
} from "../../useSessionList";

interface Args {
  enabled: boolean;
  sessionId: string;
  tasks: TaskView[];
  chatRunning: boolean;
}

/** A chat's title is saved before its task takes it, so once a reply's
 *  task read shows a task while the sidebar still has the chat untitled,
 *  the sidebar reads its chats again: once per title, not on a loop. */
export function useSidebarTitle({
  enabled,
  sessionId,
  tasks,
  chatRunning,
}: Args) {
  const queryClient = useQueryClient();
  const readFor = useRef<string | null>(null);
  const title = tasks[0]?.title ?? "";

  useEffect(() => {
    if (!enabled || !chatRunning || !sessionId || !title) return;
    const key = `${sessionId}\n${title}`;
    if (readFor.current === key) return;
    if (sidebarHasTitle(queryClient, sessionId)) return;
    readFor.current = key;
    void queryClient.invalidateQueries({ queryKey: SESSION_LIST_QUERY_KEY });
  }, [enabled, chatRunning, sessionId, title, queryClient]);
}

function sidebarHasTitle(queryClient: QueryClient, sessionId: string) {
  const list = queryClient.getQueryData<SessionListInfiniteData>(
    SESSION_LIST_QUERY_KEY,
  );
  return (
    flattenSessions(list).some(
      (session) => session.id === sessionId && !!session.title,
    ) || hasGroupedSessionTitle(queryClient, sessionId)
  );
}

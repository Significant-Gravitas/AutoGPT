import {
  getGetPinnedPageQueryKey,
  useGetPinnedPage,
} from "@/app/api/__generated__/endpoints/pages/pages";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { trackPageOpened } from "@/services/pages/pages-analytics";
import { keepPreviousData, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { pagePollInterval } from "../Page/helpers";
import type { PageLive } from "../Page/Page";
import { useFollowedRunIDs, useFollowedRunStore } from "../Page/store";
import { usePageActions } from "../Page/usePageActions";

export function usePinnedPageMount(agent: LibraryAgent) {
  const enabled = Boolean(useGetFlag(Flag.PAGES));
  const pageKey = `pinned:${agent.id}`;
  const runIDs = useFollowedRunIDs(pageKey);
  const follow = useFollowedRunStore((s) => s.follow);
  const queryClient = useQueryClient();
  const queryKey = getGetPinnedPageQueryKey(agent.id);

  const query = useGetPinnedPage(
    agent.id,
    runIDs.length ? { run_id: runIDs } : undefined,
    {
      query: {
        enabled,
        retry: false,
        select: okData,
        placeholderData: keepPreviousData,
        refetchInterval: (q) => pagePollInterval(okData(q.state.data)),
        refetchOnWindowFocus: "always",
      },
    },
  );
  // A 404 is a page unpinned or deleted elsewhere: the stock view comes back.
  const gone = query.error instanceof ApiError && query.error.status === 404;
  // A failed read under a new run's key drops the placeholder; keep the last copy.
  const [last, setLast] = useState(query.data);
  if (query.data && query.data !== last) setLast(query.data);
  const kept = last?.pinned_library_agent_id === agent.id ? last : undefined;
  const page = gone ? undefined : (query.data ?? kept);
  // A failed refetch keeps the last page, so an unpin or delete drops it.
  function dropPage() {
    setLast(undefined);
    void queryClient.resetQueries({ queryKey });
  }
  const actions = usePageActions({
    page,
    queryKey,
    onDeleted: dropPage,
    onUnpinned: dropPage,
  });

  // A disabled query still holds its cached page, which the stock view hides.
  const opened = enabled && Boolean(page);
  useEffect(() => {
    if (opened) trackPageOpened("library");
  }, [opened, agent.id]);

  const live: PageLive = {
    pageKey,
    onRunStarted: (libraryAgentID, runID) =>
      follow(pageKey, libraryAgentID, runID),
    onReviewed: () => void queryClient.invalidateQueries({ queryKey }),
  };

  return {
    enabled,
    isLoading: enabled && query.isLoading,
    page,
    live,
    actions,
  };
}

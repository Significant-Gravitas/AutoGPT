import {
  getGetPageQueryKey,
  useGetPage,
} from "@/app/api/__generated__/endpoints/pages/pages";
import { okData } from "@/app/api/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { trackPageOpened } from "@/services/pages/pages-analytics";
import { keepPreviousData, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { pagePollInterval } from "../components/Page/helpers";
import type { PageLive } from "../components/Page/Page";
import {
  useFollowedRunIDs,
  useFollowedRunStore,
} from "../components/Page/store";
import { usePageActions } from "../components/Page/usePageActions";

export function usePageView(pageID: string) {
  const runIDs = useFollowedRunIDs(pageID);
  const follow = useFollowedRunStore((s) => s.follow);
  const queryClient = useQueryClient();
  const router = useRouter();

  const query = useGetPage(
    pageID,
    runIDs.length ? { run_id: runIDs } : undefined,
    {
      query: {
        retry: false,
        select: okData,
        // Following a new run must not blank the page and reset its forms.
        placeholderData: keepPreviousData,
        refetchInterval: (q) => pagePollInterval(okData(q.state.data)),
        refetchOnWindowFocus: "always",
      },
    },
  );
  // A 404 is a page that is gone, deleted elsewhere included, so the cached copy
  // goes too; any other failure keeps it and is worth a retry.
  const gone = query.error instanceof ApiError && query.error.status === 404;
  // A failed read under a new run's key drops the placeholder; keep the last copy.
  const [last, setLast] = useState(query.data);
  if (query.data && query.data !== last) setLast(query.data);
  const kept = last?.id === pageID ? last : undefined;
  const page = gone ? undefined : (query.data ?? kept);
  const queryKey = getGetPageQueryKey(pageID);
  const actions = usePageActions({
    page,
    queryKey,
    onDeleted: () => router.push("/pages"),
  });

  const opened = Boolean(page);
  useEffect(() => {
    if (opened) trackPageOpened("pages");
  }, [opened, pageID]);

  const live: PageLive = {
    pageKey: pageID,
    onRunStarted: (libraryAgentID, runID) =>
      follow(pageID, libraryAgentID, runID),
    onReviewed: () => void queryClient.invalidateQueries({ queryKey }),
  };

  return {
    page,
    isLoading: query.isLoading,
    isMissing: !query.isLoading && !page,
    loadError: query.isError && !gone ? query.error : null,
    retry: () => void query.refetch(),
    live,
    actions,
  };
}

import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import {
  getGetHomeFeedQueryKey,
  useGetHomeFeed,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import { okData } from "@/app/api/helpers";
import type { useSuggestedTasks } from "@/app/(platform)/copilot/components/SuggestedTasks/useSuggestedTasks";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useTrackFunnelViewOnce } from "@/services/experts/use-track-funnel-view-once";
import { cardsById, feedRefreshMs, toHomeTasksView } from "./helpers";
import { useFeedCallbacks } from "./useFeedCallbacks";
import { useStickyCards } from "./useStickyCards";

const REFRESH_AFTER_MS = 400;

interface Args {
  suggestions: ReturnType<typeof useSuggestedTasks>;
  /** The page can start an idea now (a chat can be made, nothing locks it). */
  canStartIdeas: boolean;
  onMessageExpert: (expertId: string | null) => void;
  /** Today's Home showed first in this visit and already counted the view. */
  isViewCounted?: boolean;
}

/** Home's tasks: the feed read every minute (sooner while someone works) and
 *  on focus, kept steady under the person (nothing leaves without an answer),
 *  as the cards' view. Only a feed read during this visit is drawn: one the
 *  cache holds from an earlier visit is never shown as current. */
export function useHomeTasksFeed({
  suggestions,
  canStartIdeas,
  onMessageExpert,
  isViewCounted = false,
}: Args) {
  const orgID = useOrgTeamStore((state) => state.activeOrgID);
  const teamID = useOrgTeamStore((state) => state.activeTeamID);
  const query = useGetHomeFeed({
    query: {
      // Each organization and team in view reads its own feed.
      queryKey: getTeamScopedQueryKey(getGetHomeFeedQueryKey(), orgID, teamID),
      select: (response) => okData(response) ?? null,
      staleTime: 0,
      // Dropped when Home closes, and read again on every visit.
      gcTime: 0,
      refetchOnMount: "always",
      refetchInterval: (query) => feedRefreshMs(okData(query.state.data)),
      refetchOnWindowFocus: true,
    },
  });
  // Set once this visit's own read lands; later reads keep the cards.
  const [isRead, setIsRead] = useState(false);
  if (!isRead && query.isFetchedAfterMount && query.isSuccess) setIsRead(true);
  const feed = isRead ? (query.data ?? null) : null;
  const sticky = useStickyCards(feed?.cards);
  const [ideaIndex, setIdeaIndex] = useState(0);
  const refreshSoon = useRefreshSoon();
  useTrackFunnelViewOnce("home_viewed", Boolean(feed) && !isViewCounted);

  const view = feed
    ? toHomeTasksView(feed, {
        now: new Date(query.dataUpdatedAt),
        cards: sticky.cards,
        skippedHere: sticky.skippedHere,
        seenHere: sticky.seenHere,
        ideaIndex,
        startingId: suggestions.sendingId,
        canStart: canStartIdeas && suggestions.isRosterLoaded,
      })
    : null;

  const callbacks = useFeedCallbacks({
    feed,
    cards: cardsById(sticky.cards),
    sticky,
    suggestions,
    refreshSoon,
    reread: async () => (await query.refetch()).data ?? null,
    onAnotherIdea: () => setIdeaIndex((index) => index + 1),
    onMessageExpert,
  });

  return {
    view,
    attention: feed?.attention ?? [],
    // A failed refresh keeps the last feed; only this visit's first read
    // failing takes the section.
    status: feedStatus(isRead, query, Boolean(view)),
    retry: () => void query.refetch(),
    callbacks,
  } as const;
}

function feedStatus(
  isRead: boolean,
  query: { isFetchedAfterMount: boolean; isError: boolean },
  hasView: boolean,
) {
  if (!isRead)
    return query.isFetchedAfterMount && query.isError ? "error" : "loading";
  return hasView ? "ready" : "error";
}

/** One feed read per burst of answers; the cards stay steady meanwhile. */
function useRefreshSoon() {
  const queryClient = useQueryClient();
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );

  return function refreshSoon() {
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      timer.current = null;
      void queryClient.invalidateQueries({
        queryKey: getGetHomeFeedQueryKey(),
      });
    }, REFRESH_AFTER_MS);
  };
}

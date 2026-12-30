"use client";

import type { useSuggestedTasks } from "@/app/(platform)/copilot/components/SuggestedTasks/useSuggestedTasks";
import { useOrgTeamStore } from "@/services/org-team/store";
import { HomeTasks } from "../HomeTasks/HomeTasks";
import { FeedAttention } from "./components/FeedAttention/FeedAttention";
import { useHomeTasksFeed } from "./useHomeTasksFeed";

interface Props {
  suggestions: ReturnType<typeof useSuggestedTasks>;
  canStartIdeas: boolean;
  onMessageExpert: (expertId: string | null) => void;
  /** Today's Home showed first in this visit and already counted the view. */
  isViewCounted?: boolean;
}

/** Home under the message box with tasks on: the Home feed in sections,
 *  the team, finished work. Each organization and team in view has its
 *  own: a switch starts over with the new one's feed, so no card of the
 *  last one stays, and nothing reads as failed while the new one loads. */
export function HomeTasksFeed(props: Props) {
  const orgID = useOrgTeamStore((state) => state.activeOrgID);
  const teamID = useOrgTeamStore((state) => state.activeTeamID);
  return <ScopedFeed key={`${orgID}/${teamID}`} {...props} />;
}

function ScopedFeed(props: Props) {
  const { view, attention, status, retry, callbacks } = useHomeTasksFeed(props);
  return (
    <HomeTasks
      view={view}
      status={status}
      onRetry={retry}
      attention={<FeedAttention items={attention} />}
      {...callbacks}
    />
  );
}

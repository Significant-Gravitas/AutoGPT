"use client";

import type { useSuggestedTasks } from "@/app/(platform)/copilot/components/SuggestedTasks/useSuggestedTasks";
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

/** Home under the message box with tasks on: one card at a time from the
 *  Home feed, the team, finished work. */
export function HomeTasksFeed(props: Props) {
  const { view, attention, status, retry, callbacks } = useHomeTasksFeed(props);
  return (
    <HomeTasks
      view={view}
      status={status}
      onRetry={retry}
      attention={(hasCardAbove) => (
        <FeedAttention items={attention} hasCardAbove={hasCardAbove} />
      )}
      {...callbacks}
    />
  );
}

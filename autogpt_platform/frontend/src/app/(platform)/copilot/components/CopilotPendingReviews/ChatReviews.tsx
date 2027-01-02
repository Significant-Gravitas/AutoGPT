"use client";

import { type ComponentProps, useState } from "react";
import type { RunReviewTarget } from "../ChatMessagesContainer/helpers";
import { CopilotPendingReviews } from "./CopilotPendingReviews";

type ChatProps = Extract<
  ComponentProps<typeof CopilotPendingReviews>,
  { chatSessionId: string }
>;

interface Props extends Omit<
  ChatProps,
  "chatSessionId" | "alsoWaiting" | "onWaitingChange"
> {
  chatSessionId: string | null | undefined;
  runs: RunReviewTarget[];
}

// All that waits for an answer in a chat: the reviews of the workflow runs it
// started, then its own cards. A stopped plan is explained once, under the last.
export function ChatReviews({ chatSessionId, runs, ...shared }: Props) {
  const [runsWaiting, setRunsWaiting] = useState<number | null>(null);
  const [chatWaiting, setChatWaiting] = useState<number | null>(null);
  // Left to the chat's box while it has cards, or may have: its list isn't in.
  const isSaidBelow = !!chatSessionId && chatWaiting !== 0;

  return (
    <>
      {/* Not spread: a run's box takes none of the chat's own props. */}
      {runs.length > 0 && (
        <CopilotPendingReviews
          runs={runs}
          hasPlanLine={shared.hasPlanLine || isSaidBelow}
          organizationId={shared.organizationId}
          teamId={shared.teamId}
          onWaitingChange={setRunsWaiting}
        />
      )}
      {chatSessionId && (
        <CopilotPendingReviews
          {...shared}
          chatSessionId={chatSessionId}
          alsoWaiting={runsWaiting ?? 0}
          onWaitingChange={setChatWaiting}
        />
      )}
    </>
  );
}

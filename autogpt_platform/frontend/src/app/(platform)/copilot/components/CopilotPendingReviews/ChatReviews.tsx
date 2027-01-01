"use client";

import { type ComponentProps, useState } from "react";
import type { RunReviewTarget } from "../ChatMessagesContainer/helpers";
import { CopilotPendingReviews } from "./CopilotPendingReviews";

type ChatProps = Extract<
  ComponentProps<typeof CopilotPendingReviews>,
  { chatSessionId: string }
>;

interface Props
  extends Omit<ChatProps, "chatSessionId" | "alsoWaiting" | "onWaitingChange"> {
  chatSessionId: string | null | undefined;
  runs: RunReviewTarget[];
}

// All that waits for an answer in a chat: the reviews of the workflow runs it
// started, then its own cards. A stopped plan is explained once, under the last.
export function ChatReviews({ chatSessionId, runs, ...shared }: Props) {
  const [runsWaiting, setRunsWaiting] = useState(0);
  const [chatWaiting, setChatWaiting] = useState(0);

  return (
    <>
      {runs.length > 0 && (
        <CopilotPendingReviews
          runs={runs}
          hasPlanLine={shared.hasPlanLine || chatWaiting > 0}
          organizationId={shared.organizationId}
          teamId={shared.teamId}
          onWaitingChange={setRunsWaiting}
        />
      )}
      {chatSessionId && (
        <CopilotPendingReviews
          {...shared}
          chatSessionId={chatSessionId}
          alsoWaiting={runsWaiting}
          onWaitingChange={setChatWaiting}
        />
      )}
    </>
  );
}

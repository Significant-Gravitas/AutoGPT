import { convertChatSessionMessagesToUiMessages } from "@/app/(platform)/copilot/helpers/convertChatSessionToUiMessages";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { useExpertsLabels } from "@/services/experts/experts-label";

import { type Run, useRunMessages } from "../../useTeamRuns";
import { readRun } from "./helpers";

interface Args {
  run: Run;
  expert: TeamExpert;
}

export function useRunView({ run, expert }: Args) {
  const labels = useExpertsLabels();
  const sessionID = run.session_id ?? "";
  const { messages, isError, hasEarlier, ...rest } = useRunMessages(
    expert,
    sessionID,
    run.status !== "running",
  );
  const read = messages
    ? readRun({
        run,
        messages: convertChatSessionMessagesToUiMessages(sessionID, messages, {
          isComplete: run.status !== "running",
        }).messages,
        resultRow:
          messages.find(({ id }) => id === run.result_message_id)?.sequence ??
          null,
        isFromStart: !hasEarlier,
        labels,
      })
    : null;

  return {
    ...rest,
    hasEarlier,
    isLoading: messages === null && !isError,
    isError: messages === null && isError,
    instructions: read?.instructions ?? null,
    result: read?.result ?? null,
    steps: read?.steps ?? [],
  };
}

export type RunViewState = ReturnType<typeof useRunView>;

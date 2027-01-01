import { convertChatSessionMessagesToUiMessages } from "@/app/(platform)/copilot/helpers/convertChatSessionToUiMessages";
import type { getV2GetSessionResponse } from "@/app/api/__generated__/endpoints/chat/chat";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import { useMemo } from "react";

/**
 * What a chat outside the main chat page passes `useCopilotStream` about its
 * stored session, plus the stored turns' stats. The running turn's start keeps
 * a turn the server started, as after an answered approval, apart from the
 * finished answer above it, so resuming the turn keeps that answer.
 */
export function useHydratedChatSession(
  response: getV2GetSessionResponse | undefined,
  sessionId: string | null,
) {
  const session = response?.status === 200 ? response.data : null;
  const hasActiveStream = !!session?.active_stream;
  const activeTurnStartedAt = session?.active_stream?.started_at ?? null;

  // A memo, because useCopilotStream's effects depend on the message array and
  // useHydrateOnStreamEnd compares it by reference to tell a fresh read.
  const converted = useMemo(() => {
    if (!session || !sessionId) return undefined;
    return convertChatSessionMessagesToUiMessages(
      sessionId,
      session.messages ?? [],
      { isComplete: !hasActiveStream, activeTurnStartedAt },
    );
  }, [session, sessionId, hasActiveStream, activeTurnStartedAt]);

  return {
    stats: converted?.stats,
    hydration: {
      hydratedMessages: converted?.messages as
        | UIMessage<unknown, UIDataTypes, UITools>[]
        | undefined,
      activeTurnStartMessageId: converted?.activeTurnStartId ?? null,
      activeTurnStartedAt,
      hasActiveStream,
    },
  };
}

import {
  getGetOnboardingInterviewDetailsQueryKey,
  useGetOnboardingInterviewDetails,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import type { UIDataTypes, UIMessage, UITools } from "ai";

// The arms whose screens show what the interview heard.
const DETAILS_ARMS = new Set(["02-profile-card", "06-coverage-ring"]);

// Where a details query's key names its interview.
const SESSION_AT = getGetOnboardingInterviewDetailsQueryKey().length;

interface Args {
  sessionId: string | null;
  arm: string | null;
  turns: number;
  isTurnRunning: boolean;
}

// What the typed interview has heard, read once per answer of the person's
// for an arm that shows it; the server keeps each read.
export function useInterviewDetails({
  sessionId,
  arm,
  turns,
  isTurnRunning,
}: Args) {
  const query = useGetOnboardingInterviewDetails({
    query: {
      queryKey: [
        ...getGetOnboardingInterviewDetailsQueryKey(),
        sessionId,
        turns,
      ],
      enabled:
        !!sessionId &&
        !!arm &&
        DETAILS_ARMS.has(arm) &&
        turns > 0 &&
        !isTurnRunning,
      staleTime: Infinity,
      refetchOnWindowFocus: false,
      // The last read stands in while the next loads, within one interview:
      // a fresh interview after a start-over begins with none.
      placeholderData: (previous, previousQuery) =>
        previousQuery?.queryKey[SESSION_AT] === sessionId
          ? previous
          : undefined,
    },
  });
  return {
    data: query.data?.status === 200 ? (query.data.data.details ?? null) : null,
  };
}

export function answeredTurns(
  messages: UIMessage<unknown, UIDataTypes, UITools>[],
) {
  return messages.filter((message) => message.role === "user").length;
}

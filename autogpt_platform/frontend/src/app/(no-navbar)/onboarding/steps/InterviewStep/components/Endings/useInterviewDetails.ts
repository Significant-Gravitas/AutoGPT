import {
  getGetOnboardingInterviewDetailsQueryKey,
  useGetOnboardingInterviewDetails,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import type { UIDataTypes, UIMessage, UITools } from "ai";

// Where a details query's key names its interview.
const SESSION_AT = getGetOnboardingInterviewDetailsQueryKey().length;

interface Args {
  sessionId: string | null;
  turns: number;
  isTurnRunning: boolean;
}

// What the typed interview has heard, read once per answer of the person's;
// the server keeps each read. The profile panel and the meter show it.
export function useInterviewDetails({ sessionId, turns, isTurnRunning }: Args) {
  const query = useGetOnboardingInterviewDetails({
    query: {
      queryKey: [
        ...getGetOnboardingInterviewDetailsQueryKey(),
        sessionId,
        turns,
      ],
      enabled: !!sessionId && turns > 0 && !isTurnRunning,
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
  const isFailed = query.isError || (!!query.data && query.data.status !== 200);
  const read = query.data?.status === 200 ? query.data.data : null;
  return {
    data: read?.details ?? null,
    // The rows the person confirmed for the interview's take, and how many
    // more times they may put it right.
    confirmed: read?.confirmed_profile ?? null,
    correctionsLeft: read?.corrections_left ?? 0,
    // A read of the interview as it now stands has answered, with what it
    // heard or with nothing.
    hasRead: query.isSuccess && !query.isPlaceholderData && !query.isFetching,
    isFailed,
    // When the details on screen were read; null while an earlier read
    // stands in for the next.
    readAt:
      query.isPlaceholderData || !query.dataUpdatedAt
        ? null
        : query.dataUpdatedAt,
  };
}

export function answeredTurns(
  messages: UIMessage<unknown, UIDataTypes, UITools>[],
) {
  return messages.filter((message) => message.role === "user").length;
}

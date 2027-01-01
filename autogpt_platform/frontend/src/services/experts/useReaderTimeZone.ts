import { useGetV1GetUserTimezone } from "@/app/api/__generated__/endpoints/auth/auth";
import { okData } from "@/app/api/helpers";
import { getViewerTimezone } from "@/lib/timezone-utils";

/** The time zone the reader has set, which the server reads their times in. */
export function useReaderTimeZone(enabled = true) {
  const query = useGetV1GetUserTimezone({
    query: {
      enabled,
      select: (response) => okData(response)?.timezone,
    },
  });
  // The browser's own for somebody who has set none.
  const timeZone = getViewerTimezone(query.data);
  return {
    /** The browser's until theirs is known, and when it can't be read: good enough
     *  to read a time by, not to set one. */
    timeZone,
    /** To set a time by. Null until it is known. */
    known: query.data === undefined ? null : timeZone,
    isPending: query.isPending,
    isError: query.isError && query.data === undefined,
    retry: () => void query.refetch(),
  };
}

export type ReaderTimeZone = ReturnType<typeof useReaderTimeZone>;

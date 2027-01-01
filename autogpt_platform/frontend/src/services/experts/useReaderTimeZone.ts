import {
  getGetV1GetUserTimezoneQueryKey,
  useGetV1GetUserTimezone,
  usePostV1UpdateUserTimezone,
} from "@/app/api/__generated__/endpoints/auth/auth";
import type { UpdateTimezoneRequestTimezone } from "@/app/api/__generated__/models/updateTimezoneRequestTimezone";
import { okData } from "@/app/api/helpers";
import { getViewerTimezone } from "@/lib/timezone-utils";
import { useQueryClient } from "@tanstack/react-query";

const NOT_SET = "not-set";

/** The time zone the reader has set, which the server reads their times in. */
export function useReaderTimeZone(enabled = true) {
  const queryClient = useQueryClient();
  const query = useGetV1GetUserTimezone({
    query: {
      enabled,
      select: (response) => okData(response)?.timezone,
    },
  });
  const save = usePostV1UpdateUserTimezone();
  const saved = okData(save.data)?.timezone;
  const stored = query.data === NOT_SET ? (saved ?? NOT_SET) : query.data;
  // The browser's own for somebody who has set none.
  const timeZone = getViewerTimezone(stored);
  const isUnset = stored === NOT_SET;

  function saveBrowsers() {
    save.mutate(
      { data: { timezone: timeZone as UpdateTimezoneRequestTimezone } },
      {
        onSuccess: () =>
          void queryClient.invalidateQueries({
            queryKey: getGetV1GetUserTimezoneQueryKey(),
          }),
      },
    );
  }

  return {
    /** The browser's until theirs is known, and when it can't be read: good enough
     *  to read a time by, not to set one. */
    timeZone,
    /** To set a time by. Null until it is known, and while they have set none: the
     *  server would read the time in UTC then. */
    known: stored === undefined || isUnset ? null : timeZone,
    isPending: query.isPending,
    isError:
      (query.isError && stored === undefined) || (isUnset && save.isError),
    retry: () => (isUnset ? saveBrowsers() : void query.refetch()),
    /** Before they set a time: has the server read it by the clock they see. */
    settle: () => {
      if (isUnset && save.isIdle) saveBrowsers();
    },
    isUnset,
  };
}

export type ReaderTimeZone = ReturnType<typeof useReaderTimeZone>;

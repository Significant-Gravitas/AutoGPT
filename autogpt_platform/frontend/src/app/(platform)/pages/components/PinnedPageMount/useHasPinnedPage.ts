import { useGetPinnedPage } from "@/app/api/__generated__/endpoints/pages/pages";
import { okData } from "@/app/api/helpers";
import {
  Flag,
  useFlagStatus,
  useGetFlag,
} from "@/services/feature-flags/use-get-flag";

/** Whether the workflow opens on a pinned page, so nothing should pick a run first. */
export function useHasPinnedPage(libraryAgentID: string) {
  const enabled = Boolean(useGetFlag(Flag.PAGES));
  const flag = useFlagStatus(Flag.PAGES);
  // Off until the flags answer, so a run would beat the page; an answer that
  // leaves the flag out ends the wait on its default, never the timeout.
  const known = flag.ready || flag.leftOut;
  const query = useGetPinnedPage(libraryAgentID, undefined, {
    query: { enabled, retry: false, select: okData },
  });
  return {
    pending: !known || (enabled && query.isLoading),
    hasPage: enabled && Boolean(query.data),
  };
}

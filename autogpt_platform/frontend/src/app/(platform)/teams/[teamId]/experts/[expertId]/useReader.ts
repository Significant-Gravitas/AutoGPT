import { useGetV1GetUserTimezone } from "@/app/api/__generated__/endpoints/auth/auth";
import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { getViewerTimezone } from "@/lib/timezone-utils";

/** Somebody the page names: the reader, or a full name. */
export type Named = "you" | { name: string };

/** Where the reader is, and how the page names people to them. */
export function useReader(orgID: string) {
  const { user } = useAuth();
  const zone = useGetV1GetUserTimezone({
    query: { select: (response) => okData(response)?.timezone },
  });
  // The browser's own until theirs is known, and when it can't be read.
  const timeZone = getViewerTimezone(zone.data);
  const { data: members } = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData },
  });

  /** Null for nobody, and for somebody whose name isn't known. */
  function nameOf(userID: string | null): Named | null {
    if (userID === null) return null;
    if (userID === user?.id) return "you";
    const member = members?.find(({ user_id }) => user_id === userID);
    const name = member?.name?.trim() || member?.email;
    return name ? { name } : null;
  }

  return {
    timeZone,
    /** Before that, nothing should be asked that depends on it. */
    isTimeZoneKnown: !zone.isPending,
    nameOf,
  };
}

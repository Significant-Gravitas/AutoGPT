import { useGetV2ListPendingInvitationsForCurrentUser } from "@/app/api/__generated__/endpoints/invitations/invitations";
import { okData } from "@/app/api/helpers";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";

const NONE: UserInvitationResponse[] = [];

/**
 * The invitations the signed-in person hasn't answered, the one that ends
 * soonest first. The server sends none to an account that hasn't proved its
 * address. One that couldn't be read counts as none. Nothing is asked while they
 * aren't wanted.
 */
export function useWaitingInvitations({ isWanted = true } = {}) {
  const { enabled, ready } = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  const { data, isLoading } = useGetV2ListPendingInvitationsForCurrentUser({
    query: {
      enabled: enabled === true && isWanted,
      // Home's bars wait for this answer, so a failing one gives up soon.
      retry: 1,
      select: (response) => okData(response)?.toSorted(byLastDay),
    },
  });
  return {
    invitations: (enabled && data) || NONE,
    isLoading: !ready || isLoading,
  };
}

function byLastDay(a: UserInvitationResponse, b: UserInvitationResponse) {
  return new Date(a.expires_at).getTime() - new Date(b.expires_at).getTime();
}

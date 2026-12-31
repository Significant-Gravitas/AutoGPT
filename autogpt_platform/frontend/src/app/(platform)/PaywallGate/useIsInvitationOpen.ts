import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";

import {
  ANY_INVITATION,
  INVITATION_PARAM,
} from "@/components/contextual/InvitationSheet/helpers";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

/**
 * The address opens an invitation that really waits. One that was accepted
 * leaves the list while its welcome is still open, so it counts until the
 * address lets go of it.
 */
export function useIsInvitationOpen() {
  const [param] = useQueryState(INVITATION_PARAM, parseAsString);
  const { invitations, isLoading } = useWaitingInvitations();
  const [hasOpened, setHasOpened] = useState(false);
  const isWaiting =
    param === ANY_INVITATION
      ? invitations.length > 0
      : invitations.some(({ id }) => id === param);
  const isOpen = param !== null && (isWaiting || hasOpened);
  if (isOpen !== hasOpened) setHasOpened(isOpen);
  return isOpen || (param !== null && isLoading);
}

import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";

import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

import { ANY_INVITATION, INVITATION_PARAM } from "./helpers";

/**
 * The sheet is open. Joining may change what the page under it shows, which
 * waits until the person is done with the sheet.
 *
 * The address alone doesn't say so: after a reload it may still name an
 * invitation that was answered. One that was accepted leaves the list while
 * its welcome is open, so it counts until the address lets go of it.
 */
export function useIsAnsweringInvitation() {
  const [param] = useQueryState(INVITATION_PARAM, parseAsString);
  const { invitations, isLoading } = useWaitingInvitations({
    isWanted: param !== null,
  });
  const [hasOpened, setHasOpened] = useState(false);
  const isWaiting =
    param === ANY_INVITATION
      ? invitations.length > 0
      : invitations.some(({ id }) => id === param);
  const isOpen = param !== null && (isWaiting || hasOpened);
  if (isOpen !== hasOpened) setHasOpened(isOpen);
  return isOpen || (param !== null && isLoading);
}

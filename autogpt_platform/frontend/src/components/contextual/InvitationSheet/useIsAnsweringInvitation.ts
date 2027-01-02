import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";

import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

import { ANY_INVITATION, INVITATION_PARAM } from "./helpers";

/**
 * The sheet is open, or may be: that isn't known until the invitations are
 * read. Joining may change what the page under it shows, which waits until the
 * person is done with the sheet.
 */
export function useIsAnsweringInvitation() {
  const { isOpen, isLoading } = useOpenInvitation();
  return isOpen || isLoading;
}

/**
 * The sheet is open with an invitation that waits.
 *
 * The address alone doesn't say so: after a reload it may still name an
 * invitation that was answered. One that was accepted leaves the list while
 * its welcome is open, so it counts until the address lets go of it.
 */
export function useOpenInvitation() {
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
  return { isOpen, isLoading: param !== null && isLoading };
}

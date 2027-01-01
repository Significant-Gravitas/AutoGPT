import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";

import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import {
  ANY_INVITATION,
  INVITATION_PARAM,
} from "@/components/contextual/InvitationSheet/helpers";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";
import { Key, storage } from "@/services/storage/local-storage";

export function useInvitationBar() {
  const [, setParam] = useQueryState(INVITATION_PARAM, parseAsString);
  const { invitations, isLoading } = useWaitingInvitations();
  const [hidden, setHidden] = useState(readHidden);

  function handleHide() {
    const marks = invitations.map(markOf);
    storage.set(Key.INVITATION_BAR_DISMISSED, marks.join(" "));
    setHidden(marks);
  }

  return {
    invitations,
    isLoading,
    isVisible: invitations.some(
      (invitation) => !hidden.includes(markOf(invitation)),
    ),
    handleView: () => void setParam(ANY_INVITATION),
    handleHide,
  };
}

// One sent again has a new last day, so it counts as new.
function markOf({ id, expires_at }: UserInvitationResponse) {
  return `${id}@${new Date(expires_at).getTime()}`;
}

function readHidden() {
  return storage.get(Key.INVITATION_BAR_DISMISSED)?.split(" ") ?? [];
}

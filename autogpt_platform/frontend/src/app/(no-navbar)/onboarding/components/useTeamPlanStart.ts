import { parseAsString, useQueryState } from "nuqs";

import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { INVITATION_PARAM } from "@/components/contextual/InvitationSheet/helpers";
import { useOpenInvitation } from "@/components/contextual/InvitationSheet/useIsAnsweringInvitation";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

interface Args {
  onAnswered: () => void;
}

export function useTeamPlanStart({ onAnswered }: Args) {
  const [, setParam] = useQueryState(INVITATION_PARAM, parseAsString);
  const { invitations } = useWaitingInvitations();
  const { isLoading } = useOpenInvitation();

  function handleAnswered() {
    void setParam(null);
    onAnswered();
  }

  return {
    invitations,
    /** The one the address names may open over the form at any moment. */
    isOpening: isLoading,
    handleView: (invitation: UserInvitationResponse) =>
      void setParam(invitation.id),
    handleAnswered,
  };
}

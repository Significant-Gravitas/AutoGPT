import { useEffect, useRef, useState } from "react";

import { usePostV2DeclineInvitationById } from "@/app/api/__generated__/endpoints/invitations/invitations";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { dropAnsweredInvitation } from "@/services/org-team/drop-answered-invitation";
import { invitationRefusal } from "@/services/org-team/invitation-refusal";
import { useQueryClient } from "@tanstack/react-query";

export function useInvitationRow(invitation: UserInvitationResponse) {
  const queryClient = useQueryClient();
  const decline = usePostV2DeclineInvitationById();
  const [isDeclining, setIsDeclining] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);
  const declineRef = useRef<HTMLDivElement>(null);
  const wasDeclining = useRef(false);

  // The confirmation goes with the button that had the focus, so the focus
  // returns to where it was opened from.
  useEffect(() => {
    if (wasDeclining.current && !isDeclining) {
      declineRef.current?.querySelector("button")?.focus();
    }
    wasDeclining.current = isDeclining;
  }, [isDeclining]);

  async function handleDecline() {
    try {
      await decline.mutateAsync({ invitationId: invitation.id });
    } catch (error) {
      setIsDeclining(false);
      setRefusal(invitationRefusal(error));
      return;
    }
    toast({
      title: `Invitation to ${invitation.org_name} declined`,
      variant: "success",
    });
    dropAnsweredInvitation(queryClient, invitation.id);
  }

  return {
    isDeclining,
    isSendingDecline: decline.isPending,
    refusal,
    declineRef,
    askToDecline: () => {
      setRefusal(null);
      setIsDeclining(true);
    },
    handleDecline,
    keepInvitation: () => setIsDeclining(false),
  };
}

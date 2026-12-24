"use client";

import { useState } from "react";

import {
  useGetV2ListPendingInvitationsForCurrentUser,
  usePostV2AcceptInvitationById,
  usePostV2DeclineInvitationById,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { invitationRefusal } from "@/services/org-team/invitation-refusal";
import { useEnterJoinedOrganization } from "@/services/org-team/useEnterJoinedOrganization";

export function useMyInvitationsSection() {
  const { user } = useAuth();
  const invitationsQuery = useGetV2ListPendingInvitationsForCurrentUser({
    query: {
      select: (res) => res.data as UserInvitationResponse[],
    },
  });
  const { enterJoinedOrganization } = useEnterJoinedOrganization();
  const { mutateAsync: acceptInvitation } = usePostV2AcceptInvitationById();
  const { mutateAsync: declineInvitation } = usePostV2DeclineInvitationById();
  const [answeringId, setAnsweringId] = useState<string | null>(null);
  const [enteringId, setEnteringId] = useState<string | null>(null);
  const [refusals, setRefusals] = useState<Record<string, string>>({});

  async function answer(
    invitation: UserInvitationResponse,
    send: (args: { invitationId: string }) => Promise<unknown>,
  ) {
    setAnsweringId(invitation.id);
    setRefusals((current) => withoutKey(current, invitation.id));
    try {
      await send({ invitationId: invitation.id });
      return true;
    } catch (error) {
      setRefusals((current) => ({
        ...current,
        [invitation.id]: invitationRefusal(error),
      }));
      return false;
    } finally {
      setAnsweringId(null);
    }
  }

  async function handleAccept(invitation: UserInvitationResponse) {
    if (!(await answer(invitation, acceptInvitation))) return;
    toast({ title: `You joined ${invitation.org_name}`, variant: "success" });
    setEnteringId(invitation.id);
    await enterJoinedOrganization(invitation.org_id);
    setEnteringId(null);
  }

  async function handleDecline(invitation: UserInvitationResponse) {
    if (!(await answer(invitation, declineInvitation))) return;
    toast({
      title: `Invitation to ${invitation.org_name} declined`,
      variant: "success",
    });
    invitationsQuery.refetch();
  }

  return {
    invitations: invitationsQuery.data ?? [],
    userEmail: user?.email ?? null,
    answeringId: answeringId ?? enteringId,
    refusals,
    handleAccept,
    handleDecline,
  };
}

function withoutKey(record: Record<string, string>, key: string) {
  const next = { ...record };
  delete next[key];
  return next;
}

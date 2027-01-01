import { useQueryClient } from "@tanstack/react-query";
import { parseAsString, useQueryState } from "nuqs";
import { useEffect, useState } from "react";

import {
  usePostV2AcceptInvitationById,
  usePostV2DeclineInvitationById,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import { getGetV2GetPersonalOrganizationContextQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { dropAnsweredInvitation } from "@/services/org-team/drop-answered-invitation";
import { invitationRefusal } from "@/services/org-team/invitation-refusal";
import {
  rereadOrganizations,
  useEnterJoinedOrganization,
} from "@/services/org-team/useEnterJoinedOrganization";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

import { ANY_INVITATION, INVITATION_PARAM } from "./helpers";

interface Args {
  /** Leaves the page the sheet is on, which then keeps its address, or closes
   * the sheet by clearing that. */
  onDone?: () => void;
}

export function useInvitationSheet({ onDone }: Args) {
  const [param, setParam] = useQueryState(INVITATION_PARAM, parseAsString);
  const queryClient = useQueryClient();
  const { invitations, isLoading } = useWaitingInvitations();
  const accept = usePostV2AcceptInvitationById();
  const decline = usePostV2DeclineInvitationById();
  const { enterJoinedOrganization } = useEnterJoinedOrganization();
  const [joined, setJoined] = useState<UserInvitationResponse | null>(null);
  const [isDeclining, setIsDeclining] = useState(false);
  const [isEntering, setIsEntering] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);

  const isAnyWanted = param === ANY_INVITATION;
  const picked =
    joined ??
    invitations.find(({ id }) => id === param) ??
    (isAnyWanted && invitations.length === 1 ? invitations[0] : null);
  const [isLeaving, setIsLeaving] = useState(false);
  if (isLeaving && param === null) {
    setIsLeaving(false);
    setJoined(null);
    setIsDeclining(false);
  }
  const isOpen =
    param !== null &&
    (!isLeaving || joined !== null) &&
    (picked !== null || (isAnyWanted && invitations.length > 1));
  const isBusy = accept.isPending || decline.isPending || isEntering;

  // The sheet slides away with what it last showed, whatever is left to answer.
  const [shown, setShown] = useState({ picked, isJoined: false });
  const isJoined = joined !== null;
  if (isOpen && (shown.picked !== picked || shown.isJoined !== isJoined)) {
    setShown({ picked, isJoined });
  }

  // An address nothing answers to must not open a later invitation by itself.
  const isStale = param !== null && !isLoading && !isOpen && !isLeaving;
  useEffect(() => {
    if (isStale) void setParam(null);
  }, [isStale, setParam]);

  // Another one may have been open before the list: its answer isn't this one's.
  function handlePick(invitation: UserInvitationResponse) {
    setIsDeclining(false);
    setRefusal(null);
    void setParam(invitation.id);
  }

  function close() {
    void setParam(null);
    setJoined(null);
    setIsDeclining(false);
    setRefusal(null);
  }

  // Changing the address now would cancel the way to the next page.
  function finish() {
    if (!onDone) return close();
    setIsLeaving(true);
    onDone();
  }

  function handleClose() {
    if (isBusy) return;
    if (joined) finish();
    else close();
  }

  async function handleJoin() {
    if (!picked) return;
    setRefusal(null);
    try {
      await accept.mutateAsync({ invitationId: picked.id });
    } catch (error) {
      setRefusal(invitationRefusal(error, picked));
      return;
    }
    setJoined(picked);
    // Named, so that the next one waiting doesn't open in its place.
    void setParam(picked.id);
    dropAnsweredInvitation(queryClient, picked.id);
    void rereadOrganizations();
    // The organization's plan may cover them now. A page that is done with the
    // sheet through `onDone` asks then: the answer may take it away.
    void queryClient.invalidateQueries({
      queryKey: getGetV2GetPersonalOrganizationContextQueryKey(),
      refetchType: onDone ? "none" : "all",
    });
  }

  async function handleDecline() {
    if (!picked) return;
    try {
      await decline.mutateAsync({ invitationId: picked.id });
    } catch (error) {
      setIsDeclining(false);
      setRefusal(invitationRefusal(error, picked));
      return;
    }
    toast({
      title: `Invitation to ${picked.org_name} declined`,
      variant: "success",
    });
    if (invitations.length === 1) finish();
    else close();
    dropAnsweredInvitation(queryClient, picked.id);
  }

  async function handleEnter(path?: string) {
    if (!joined) return;
    setIsEntering(true);
    try {
      await enterJoinedOrganization(joined.org_id, path);
    } finally {
      setIsEntering(false);
      setJoined(null);
    }
  }

  return {
    isOpen,
    invitations,
    picked: isOpen ? picked : shown.picked,
    isJoined: isOpen ? isJoined : shown.isJoined,
    refusal,
    isDeclining,
    isJoining: accept.isPending,
    isSendingDecline: decline.isPending,
    isEntering,
    handlePick,
    handleClose,
    handleJoin,
    handleDecline,
    handleEnter,
    askToDecline: () => {
      setRefusal(null);
      setIsDeclining(true);
    },
    keepInvitation: () => setIsDeclining(false),
  };
}

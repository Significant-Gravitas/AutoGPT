"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useParams, useRouter } from "next/navigation";
import { useState } from "react";

import {
  getGetV2ListPendingInvitationsForCurrentUserQueryKey,
  useGetV2GetInvitationDetails,
  usePostV2AcceptInvitation,
  usePostV2DeclineInvitation,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import { useGetV1CheckIfOnboardingIsCompleted } from "@/app/api/__generated__/endpoints/onboarding/onboarding";
import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { invitePath } from "@/services/org-team/invitation-link";
import {
  invitationRefusal,
  needsVerifiedEmail,
} from "@/services/org-team/invitation-refusal";
import { useEnterJoinedOrganization } from "@/services/org-team/useEnterJoinedOrganization";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";

import {
  getLoginRedirect,
  hasRole,
  resolveView,
  TOKEN_PATTERN,
} from "./helpers";
import { useConfirmedAddress } from "./useConfirmedAddress";

export function useOrgInvitePage() {
  const params = useParams();
  const rawToken = typeof params.token === "string" ? params.token : "";
  const token = TOKEN_PATTERN.test(rawToken) ? rawToken : null;
  const router = useRouter();
  const queryClient = useQueryClient();
  const { user, isUserLoading, logOut, refreshSession } = useAuth();
  const { toast } = useToast();
  const { enterJoinedOrganization } = useEnterJoinedOrganization();
  const [hasJoined, setHasJoined] = useState(false);
  const [hasDeclined, setHasDeclined] = useState(false);
  const [isDeclining, setIsDeclining] = useState(false);
  const [isEntering, setIsEntering] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);

  const detailsQuery = useGetV2GetInvitationDetails(token ?? "", {
    query: {
      enabled: Boolean(token) && Boolean(user),
      retry: false,
      select: (res) => res.data as InvitationDetailsResponse,
    },
  });
  const accept = usePostV2AcceptInvitation();
  const decline = usePostV2DeclineInvitation();
  const details = detailsQuery.data;
  const { data: isOnboardingComplete } = useGetV1CheckIfOnboardingIsCompleted({
    query: {
      enabled: Boolean(user),
      select: (res) => okData(res)?.is_completed,
    },
  });

  const isAddressInDoubt =
    user?.email_verified === false || needsVerifiedEmail(refusal);
  const address = useConfirmedAddress({
    user,
    isNeeded: isAddressInDoubt && !!details && hasRole(details),
  });
  // What the server said before the address was confirmed.
  const [wasConfirmed, setWasConfirmed] = useState(false);
  if (address.isConfirmed && !wasConfirmed) {
    setWasConfirmed(true);
    setRefusal(null);
  }

  function forgetWaitingInvitations() {
    void queryClient.invalidateQueries({
      queryKey: getGetV2ListPendingInvitationsForCurrentUserQueryKey(),
    });
  }

  // The buttons stay busy until the organization is open: opening it can wait
  // for the account's flags.
  async function handleEnter(path?: string) {
    if (!details?.org_id) return;
    setIsEntering(true);
    await enterJoinedOrganization(details.org_id, path);
    setIsEntering(false);
  }

  async function handleJoin() {
    if (!token || !details) return;
    setRefusal(null);
    try {
      await accept.mutateAsync({ token });
    } catch (error) {
      setRefusal(invitationRefusal(error, details));
      return;
    }
    setHasJoined(true);
    forgetWaitingInvitations();
  }

  async function handleDecline() {
    if (!token) return;
    try {
      await decline.mutateAsync({ token });
    } catch (error) {
      setIsDeclining(false);
      setRefusal(invitationRefusal(error));
      return;
    }
    setHasDeclined(true);
    forgetWaitingInvitations();
  }

  // The session starts on this page, which has to learn of it.
  async function handleSignedUp() {
    const { user: newUser } = await refreshSession();
    if (!newUser) window.location.reload();
  }

  async function handleSwitchAccount() {
    try {
      await logOut();
    } catch {
      toast({
        title: "Couldn't sign you out",
        description: "Check your connection and try again.",
        variant: "destructive",
      });
      return;
    }
    if (token) window.location.href = getLoginRedirect(token);
  }

  // A second try shows the page opening again, not the failure.
  const isRetrying = detailsQuery.isError && detailsQuery.isFetching;

  return {
    view: resolveView({
      hasToken: Boolean(token),
      isUserLoading:
        isUserLoading || isRetrying || (address.isOpening && !refusal),
      isSignedIn: Boolean(user),
      details,
      detailsError: detailsQuery.error,
      isAddressUnproven: isAddressInDoubt && !address.isConfirmed,
      hasJoined,
      hasDeclined,
    }),
    details,
    detailsError: detailsQuery.error,
    userEmail: user?.email ?? null,
    isNewAccount: isOnboardingComplete === false,
    invitePath: invitePath(token ?? ""),
    loginRedirect: token ? getLoginRedirect(token) : "/login",
    refusal,
    isDeclining,
    isJoining: accept.isPending,
    isSendingDecline: decline.isPending,
    isEntering,
    handleJoin,
    handleDecline,
    handleEnter,
    handleSignedUp,
    handleSwitchAccount,
    isCheckingAddress: address.isChecking,
    handleCheckAddress: address.handleCheck,
    handleGoHome: () => router.push(HOME_PATH),
    handleRetry: () => void detailsQuery.refetch(),
    askToDecline: () => {
      setRefusal(null);
      setIsDeclining(true);
    },
    keepInvitation: () => setIsDeclining(false),
  };
}

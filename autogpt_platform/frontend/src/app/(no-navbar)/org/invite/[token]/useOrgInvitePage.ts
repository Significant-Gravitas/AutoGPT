"use client";

import {
  useGetV2GetInvitationDetails,
  usePostV2AcceptInvitation,
  usePostV2DeclineInvitation,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { invitationRefusal } from "@/services/org-team/invitation-refusal";
import { useEnterJoinedOrganization } from "@/services/org-team/useEnterJoinedOrganization";
import { useParams } from "next/navigation";
import { useState } from "react";

import {
  getLoginRedirect,
  getSignupRedirect,
  invitePath,
  resolveView,
  TOKEN_PATTERN,
} from "./helpers";

export function useOrgInvitePage() {
  const params = useParams();
  const rawToken = typeof params.token === "string" ? params.token : "";
  const token = TOKEN_PATTERN.test(rawToken) ? rawToken : null;
  const { user, isUserLoading, logOut } = useAuth();
  const { toast } = useToast();
  const { enterJoinedOrganization } = useEnterJoinedOrganization();
  const [hasDeclined, setHasDeclined] = useState(false);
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

  // The buttons stay busy until the organization is open: opening it can wait
  // for the account's flags.
  async function enter(orgID: string) {
    setIsEntering(true);
    await enterJoinedOrganization(orgID);
    setIsEntering(false);
  }

  async function handleAccept() {
    if (!token || !details) return;
    setRefusal(null);
    try {
      await accept.mutateAsync({ token });
    } catch (error) {
      setRefusal(invitationRefusal(error));
      return;
    }
    toast({ title: `You joined ${details.org_name}`, variant: "success" });
    if (details.org_id) await enter(details.org_id);
  }

  async function handleDecline() {
    if (!token) return;
    setRefusal(null);
    try {
      await decline.mutateAsync({ token });
    } catch (error) {
      setRefusal(invitationRefusal(error));
      return;
    }
    setHasDeclined(true);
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

  function handleOpenOrganization() {
    if (details?.org_id) void enter(details.org_id);
  }

  return {
    view: resolveView({
      hasToken: Boolean(token),
      isUserLoading,
      isSignedIn: Boolean(user),
      details,
      detailsError: detailsQuery.error,
      hasDeclined,
    }),
    details,
    detailsError: detailsQuery.error,
    userEmail: user?.email ?? null,
    invitePath: invitePath(token ?? ""),
    loginRedirect: token ? getLoginRedirect(token) : "/login",
    signupRedirect: token ? getSignupRedirect(token) : "/signup",
    refusal,
    isAccepting: accept.isPending || isEntering,
    isDeclining: decline.isPending,
    handleAccept,
    handleDecline,
    handleSwitchAccount,
    handleOpenOrganization,
  };
}

"use client";

import { createIconComponent } from "@/components/atoms/Icon/Icon";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import {
  formatInvitationDay,
  invitedRole,
} from "@/services/org-team/invitation-words";
import { Mail01Icon } from "@hugeicons/core-free-icons";

import { HomeBar } from "../HomeBar/HomeBar";
import { NotificationBanner } from "../NotificationBanner/NotificationBanner";
import { useInvitationBar } from "./useInvitationBar";

const Mail = createIconComponent(Mail01Icon);

/**
 * One bar at most: a waiting invitation, or else the offer to turn on
 * notifications. None until it is known whether an invitation waits, so that
 * one bar never gives way to another as the page opens.
 */
export function HomeNotices() {
  const { invitations, isLoading, isVisible, handleView, handleHide } =
    useInvitationBar();

  if (isLoading) return null;
  if (!isVisible) return <NotificationBanner />;
  return (
    <HomeBar
      icon={Mail}
      action={invitations.length === 1 ? "View invitation" : "View invitations"}
      onAction={handleView}
      dismissLabel="Hide invitation"
      onDismiss={handleHide}
    >
      {invitations.length === 1
        ? describeInvitation(invitations[0])
        : `${invitations.length} invitations are waiting for you.`}
    </HomeBar>
  );
}

function describeInvitation(invitation: UserInvitationResponse) {
  const isPlainMember = !invitation.is_admin && !invitation.is_billing_manager;
  const role = isPlainMember ? "" : ` as ${invitedRole(invitation)}`;
  return `You're invited to join ${invitation.org_name}${role}. It stays open until ${formatInvitationDay(invitation.expires_at)}.`;
}

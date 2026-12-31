"use client";

import { parseAsString, useQueryState } from "nuqs";

import { createIconComponent } from "@/components/atoms/Icon/Icon";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import {
  createLabel,
  START_ORGANIZATION,
  START_ORGANIZATION_PARAM,
} from "@/components/contextual/StartOrganization/helpers";
import { StartOrganizationDialog } from "@/components/contextual/StartOrganization/StartOrganizationDialog";
import {
  formatOpenUntil,
  invitedRole,
} from "@/services/org-team/invitation-words";
import { Building03Icon, Mail01Icon } from "@hugeicons/core-free-icons";

import { HomeBar } from "../HomeBar/HomeBar";
import { NotificationBanner } from "../NotificationBanner/NotificationBanner";
import { useGivesWayToPlanCard } from "./useGivesWayToPlanCard";
import { useInvitationBar } from "./useInvitationBar";
import { usePlanBar } from "./usePlanBar";

const Mail = createIconComponent(Mail01Icon);
const Building = createIconComponent(Building03Icon);

/**
 * Home's bar, one at most, and the dialog the second one opens
 * (`START_ORGANIZATION_HREF`).
 */
export function HomeNotices() {
  const [param, setParam] = useQueryState(
    START_ORGANIZATION_PARAM,
    parseAsString,
  );
  return (
    <>
      <HomeNotice onStart={() => void setParam(START_ORGANIZATION)} />
      <StartOrganizationDialog
        open={param === START_ORGANIZATION}
        onOpenChange={(open) => {
          if (!open) void setParam(null);
        }}
      />
    </>
  );
}

interface Props {
  onStart: () => void;
}

// In this order: a waiting invitation, a team plan that waits for its
// organization, the offer to turn on notifications. None until it is known
// what waits, so that one bar never gives way to another as the page opens, and
// none while Home has a card about the plan.
function HomeNotice({ onStart }: Props) {
  const invitationBar = useInvitationBar();
  const planBar = usePlanBar();
  const isGivingWay = useGivesWayToPlanCard();
  const { invitations } = invitationBar;

  if (invitationBar.isLoading || planBar.isLoading || isGivingWay) return null;
  if (invitationBar.isVisible) {
    const isOne = invitations.length === 1;
    return (
      <HomeBar
        icon={Mail}
        action={isOne ? "View invitation" : "View invitations"}
        onAction={invitationBar.handleView}
        dismissLabel="Hide invitation"
        onDismiss={invitationBar.handleHide}
      >
        {isOne
          ? describeInvitation(invitations[0])
          : `${invitations.length} invitations are waiting for you.`}
      </HomeBar>
    );
  }
  if (planBar.plan && planBar.isVisible) {
    return (
      <HomeBar
        icon={Building}
        action={createLabel(planBar.plan.name ?? "")}
        onAction={onStart}
        dismissLabel="Hide team plan"
        onDismiss={planBar.handleHide}
      >
        {describePlan(planBar.plan.name)}
      </HomeBar>
    );
  }
  return <NotificationBanner />;
}

function describeInvitation(invitation: UserInvitationResponse) {
  const isPlainMember = !invitation.is_admin && !invitation.is_billing_manager;
  const role = isPlainMember ? "" : ` as ${invitedRole(invitation)}`;
  return `You're invited to join ${invitation.org_name}${role}. It stays open until ${formatOpenUntil(invitation.expires_at)}.`;
}

function describePlan(name: string | null) {
  return name
    ? `Your team plan for ${name} is ready. Create ${name} to start using it.`
    : "Your team plan is ready. Create your organization to start using it.";
}

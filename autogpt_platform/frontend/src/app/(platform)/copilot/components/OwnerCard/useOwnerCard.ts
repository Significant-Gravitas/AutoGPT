import { useState } from "react";

import { useGetV2ListPendingInvitations } from "@/app/api/__generated__/endpoints/invitations/invitations";
import {
  useGetV2GetOrganizationDetails,
  useGetV2GetOrganizationPlan,
  useGetV2ListOrganizationMembers,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";

import { isStillOpen, isWorthOffering } from "./helpers";

export function useOwnerCard() {
  const { user } = useAuth();
  const areOrgsOn = useGetFlag(Flag.SHOW_ORG_SETTINGS) === true;
  const org = useOrgTeamStore((state) =>
    state.orgs.find(({ id }) => id === state.activeOrgID),
  );
  const isOpen = useOrgTeamStore(isWorkspaceOpen);
  const hasOtherTeams = useOrgTeamStore((state) =>
    state.teams.some((team) => !team.isDefault),
  );
  const orgId = org?.id ?? "";
  const [hidden, setHidden] = useState(readHidden);

  const mayAsk =
    areOrgsOn && isOpen && !!org && !org.isPersonal && !hidden.includes(orgId);
  const request = getTenantRequestInit(orgId, null);
  const planQuery = useGetV2GetOrganizationPlan(orgId, {
    request,
    query: { enabled: mayAsk, select: okData },
  });
  // Everyone may read the plan; it says who could be the owner, so nobody
  // else asks for the rest.
  const plan = planQuery.data;
  const mayBeOwner = mayAsk && plan?.can_renew === true;
  const membersQuery = useGetV2ListOrganizationMembers(orgId, {
    request,
    query: { enabled: mayBeOwner, select: okData },
  });
  const members = membersQuery.data;
  const isOwner =
    mayBeOwner &&
    !!members?.some((member) => member.is_owner && member.user_id === user?.id);
  const invitationsQuery = useGetV2ListPendingInvitations(
    orgId,
    { include_expired: true },
    { request, query: { enabled: isOwner, select: okData } },
  );
  const invitations = invitationsQuery.data;
  const { data: details } = useGetV2GetOrganizationDetails(orgId, {
    request,
    query: { enabled: isOwner, select: okData },
  });

  // Decided once each time Home opens, so that the card doesn't leave with
  // the last seat, right after the owner gave it away.
  const [isOffered, setIsOffered] = useState<boolean | null>(null);
  if (
    isOffered === null &&
    isOwner &&
    plan &&
    members &&
    invitations &&
    details
  ) {
    const seatsTaken =
      plan.seats_in_use ??
      members.length + invitations.filter(isStillOpen).length;
    setIsOffered(
      isWorthOffering({ plan, seatsTaken, createdAt: details.created_at }),
    );
  }

  function handleHide() {
    const next = [...hidden, orgId];
    storage.set(Key.OWNER_CARD_HIDDEN, next.join(" "));
    setHidden(next);
  }

  async function refresh() {
    const [freshPlan, freshMembers, freshInvitations] = await Promise.all([
      planQuery.refetch(),
      membersQuery.refetch(),
      invitationsQuery.refetch(),
    ]);
    return {
      plan: freshPlan.data ?? plan,
      members: freshMembers.data ?? [],
      invitations: freshInvitations.data ?? [],
    };
  }

  const isReady = isOwner && org && plan && members && invitations;
  return {
    card:
      isOffered && isReady
        ? { org, plan, members, invitations, hasOtherTeams, refresh }
        : null,
    handleHide,
  };
}

export type OwnerCardData = NonNullable<
  ReturnType<typeof useOwnerCard>["card"]
>;

function readHidden() {
  return storage.get(Key.OWNER_CARD_HIDDEN)?.split(" ") ?? [];
}

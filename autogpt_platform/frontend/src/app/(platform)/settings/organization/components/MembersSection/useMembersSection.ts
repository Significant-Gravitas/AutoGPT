"use client";

import { useState } from "react";

import { useGetV2ListPendingInvitations } from "@/app/api/__generated__/endpoints/invitations/invitations";
import {
  useGetV2GetOrganizationPlan,
  useGetV2ListWorkspaces,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useNowMinute } from "@/hooks/useNowMinute";
import { msUntilPlanStatusChanges } from "@/services/org-team/plan-status";
import { nameOnRecord } from "@/components/contextual/PlanContact/message";
import {
  askedAs,
  THE_OWNER,
} from "@/components/contextual/PlanContact/owner-message";

import { flagsToRole } from "../../roleAccess";
import {
  firstName,
  invitedTeamNames,
  matchesSearch,
  personName,
  sortMembers,
  splitInvitations,
} from "./helpers";
import { planMailHref } from "./mail";
import { invitedFromSeats, isPlanStopped } from "./plan";

const SEARCH_ABOVE = 20;

interface Args {
  org: OrgResponse;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
  isAdmin: boolean;
}

export function useMembersSection({
  org,
  members,
  currentMember,
  isAdmin,
}: Args) {
  const [search, setSearch] = useState("");
  const seesInvitations = isAdmin || Boolean(currentMember?.is_billing_manager);
  // An invitation runs out while the page is open.
  useNowMinute(seesInvitations);

  const planQuery = useGetV2GetOrganizationPlan(org.id, {
    query: {
      select: (res) => (res.status === 200 ? res.data : undefined),
      refetchInterval: (query) => {
        const response = query.state.data;
        return msUntilPlanStatusChanges(
          response?.status === 200 ? response.data : null,
        );
      },
    },
  });

  const invitationsQuery = useGetV2ListPendingInvitations(
    org.id,
    { include_expired: true },
    {
      query: {
        enabled: seesInvitations,
        select: (res) => res.data as InvitationResponse[],
      },
    },
  );

  const teamsQuery = useGetV2ListWorkspaces(org.id, undefined, {
    query: {
      enabled: seesInvitations,
      select: (res) => res.data as TeamResponse[],
    },
  });

  // Asking again after a failure keeps the page as it is.
  const hasInvitationsFailed =
    !invitationsQuery.data && invitationsQuery.errorUpdateCount > 0;
  const isLoadingInvitations =
    invitationsQuery.isLoading && !hasInvitationsFailed;
  const plan = planQuery.data;
  const teams = teamsQuery.data ?? [];
  const invitations = splitInvitations(invitationsQuery.data ?? []);
  const invitedCount =
    invitationsQuery.data || isLoadingInvitations
      ? invitations.waiting.length
      : invitedFromSeats(plan, members.length);
  const peopleCount =
    members.length + invitations.waiting.length + invitations.expired.length;
  const isSearching = search.trim() !== "";

  const owner = members.find((member) => member.is_owner);
  const ownerName = owner ? askedAs(owner) : THE_OWNER;
  const hasAdmins = members.some(
    (member) => member.is_admin && !member.is_owner,
  );
  const isPlainMember =
    currentMember !== null &&
    !isAdmin &&
    flagsToRole(currentMember) === "member";

  function matchesInvitation(invitation: InvitationResponse) {
    return !isSearching || matchesSearch(search, invitation.email);
  }

  const waiting = invitations.waiting.filter(matchesInvitation);
  const expired = invitations.expired.filter(matchesInvitation);
  const shownMembers = sortMembers(members).filter(
    (member) =>
      !isSearching || matchesSearch(search, member.name, member.email),
  );

  return {
    plan,
    isPlanLoading: planQuery.isLoading,
    teams,
    teamNamesOf: (invitation: InvitationResponse) =>
      invitedTeamNames(invitation, teams),
    hasInvitations: invitationsQuery.data !== undefined,
    isLoadingInvitations,
    hasInvitationsFailed,
    isRetryingInvitations: invitationsQuery.isFetching,
    refetchInvitations: invitationsQuery.refetch,
    invitedCount,
    invitations: invitationsQuery.data ?? [],
    allWaiting: invitationsQuery.data ? invitations.waiting : null,
    nextToEnd: invitations.waiting.at(0),
    waiting,
    expired,
    shownMembers,
    hasInvitationGroups:
      isLoadingInvitations ||
      hasInvitationsFailed ||
      waiting.length > 0 ||
      expired.length > 0,
    // Invitations that didn't load weren't looked through.
    isNobodyFound:
      !isLoadingInvitations &&
      !hasInvitationsFailed &&
      waiting.length + expired.length + shownMembers.length === 0,
    isPlainMember,
    ownerName,
    whoInvites: hasAdmins ? `${ownerName} and the admins` : ownerName,
    whomToAsk: hasAdmins ? `${ownerName} or an admin` : ownerName,
    askOwnerHref:
      plan && isPlanStopped(plan) && owner && currentMember && isPlainMember
        ? planMailHref({
            plan,
            orgName: org.name,
            ownerEmail: owner.email,
            ownerName: nameOnRecord(owner.name),
            senderName: personName(currentMember),
          })
        : null,
    hasSearch: peopleCount > SEARCH_ABOVE || search !== "",
    isSearching,
    search,
    setSearch,
  };
}

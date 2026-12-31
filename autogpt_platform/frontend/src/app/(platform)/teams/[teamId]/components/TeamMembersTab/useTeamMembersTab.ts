"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useState } from "react";

import {
  getGetV2GetWorkspaceDetailsQueryKey,
  getGetV2ListWorkspacesQueryKey,
  getV2ListWorkspaces,
  useGetV2ListWorkspaceMembers,
  usePostV2LeaveWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useGetV2ListPendingInvitations } from "@/app/api/__generated__/endpoints/invitations/invitations";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { syncMemberTeams } from "@/services/org-team/member-teams";

import { useNowMinute } from "@/hooks/useNowMinute";

import { matchPeople } from "../../../people";
import { useTeamRights } from "../../../useTeamRights";
import { ROWS_SHOWN, SEARCH_FROM, sortMembers } from "./helpers";

interface Args {
  orgID: string;
  team: TeamResponse;
}

export function useTeamMembersTab({ orgID, team }: Args) {
  const router = useRouter();
  const queryClient = useQueryClient();
  const [isLeaveOpen, setIsLeaveOpen] = useState(false);

  const membersQuery = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData },
  });

  const now = useNowMinute();
  const { userID, isOrgAdmin, canChange, ownerID } = useTeamRights(orgID);
  const mayChange = canChange(team);
  const [query, setQuery] = useState("");
  const [showsAll, setShowsAll] = useState(false);
  const [openedID, setOpenedID] = useState<string | null>(null);
  const [removingID, setRemovingID] = useState<string | null>(null);

  // Only the organization's owner and admins may read who is invited.
  const { data: invitations } = useGetV2ListPendingInvitations(
    orgID,
    undefined,
    { query: { select: okData, enabled: isOrgAdmin && !team.is_default } },
  );

  const members = sortMembers(membersQuery.data ?? [], userID);
  const matching = matchPeople(members, query);
  const isSearching = query.trim() !== "";
  const shown =
    showsAll || isSearching ? matching : matching.slice(0, ROWS_SHOWN);
  const adminCount = members.filter((member) => member.is_admin).length;
  const opened = members.find((member) => member.user_id === openedID) ?? null;

  const { mutateAsync: leaveTeam, isPending: isLeaving } =
    usePostV2LeaveWorkspace({
      mutation: {
        onError: (error) => {
          toast({
            title: "Couldn't leave the team",
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  async function handleLeaveConfirmed() {
    try {
      await leaveTeam({ orgId: orgID, wsId: team.id });
    } catch {
      // onError has told them; the dialog stays open to try again.
      return;
    }
    toast({ title: `You left ${team.name}`, variant: "success" });
    setIsLeaveOpen(false);
    try {
      const teams = await getV2ListWorkspaces(orgID);
      if (teams.status === 200) syncMemberTeams(orgID, teams.data);
    } catch {
      // They left all the same; the list catches up on its next read.
    } finally {
      void queryClient.invalidateQueries({
        queryKey: getGetV2ListWorkspacesQueryKey(orgID),
      });
      void queryClient.invalidateQueries({
        queryKey: getGetV2GetWorkspaceDetailsQueryKey(orgID, team.id),
      });
      router.push("/teams");
    }
  }

  return {
    now,
    userID,
    ownerID,
    mayChange,
    members,
    shown,
    hiddenCount: matching.length - shown.length,
    showAll: () => setShowsAll(true),
    // Somebody who is searching needs the field to stop.
    hasSearch: members.length >= SEARCH_FROM || isSearching,
    query,
    setQuery,
    invited: (invitations ?? []).filter(
      (invitation) =>
        invitation.team_ids.includes(team.id) &&
        new Date(invitation.expires_at).getTime() > now,
    ),
    opened,
    isOpenedOnlyAdmin: opened?.is_admin === true && adminCount === 1,
    setOpenedID,
    removing: members.find((member) => member.user_id === removingID) ?? null,
    setRemovingID,
    isLoading: membersQuery.isLoading,
    isError: membersQuery.isError,
    refetch: membersQuery.refetch,
    canLeave: team.is_member && !team.is_default,
    isLeaveOpen,
    setIsLeaveOpen,
    isLeaving,
    handleLeaveConfirmed,
  };
}

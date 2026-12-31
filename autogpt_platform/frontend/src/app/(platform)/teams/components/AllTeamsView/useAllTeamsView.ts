"use client";

import { useState } from "react";

import {
  useGetV2ListWorkspaces,
  usePostV2SelfJoinOpenWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgDetails } from "@/services/org-team/useOrgDetails";

import { countLabel, groupTeams, matchTeams, whoCanStart } from "../../helpers";
import { useArrivalMarker } from "../../useArrivalMarker";
import { useRefreshTeams } from "../../useRefreshTeams";
import { useTeamRights } from "../../useTeamRights";
import type { TeamDialog } from "../TeamRowMenu/TeamRowMenu";

// A list this long can be read at a glance.
const MAX_TEAMS_WITHOUT_SEARCH = 7;

interface Args {
  orgID: string;
  orgName: string;
}

export function useAllTeamsView({ orgID, orgName }: Args) {
  const [query, setQuery] = useState("");
  const [newTeamName, setNewTeamName] = useState("");
  const [joiningIDs, setJoiningIDs] = useState<string[]>([]);
  const [joinedIDs, setJoinedIDs] = useState<string[]>([]);

  const org = useOrgTeamStore((state) =>
    state.orgs.find((each) => each.id === orgID),
  );
  const {
    isOrgAdmin,
    members,
    canChange,
    isLoading: areRightsLoading,
  } = useTeamRights(orgID);
  const { organization } = useOrgDetails();
  const [isNewTeamOpen, setIsNewTeamOpen] = useArrivalMarker("new");
  const [opened, setOpened] = useState<{
    kind: TeamDialog;
    teamID: string;
  } | null>(null);
  const refreshTeams = useRefreshTeams(orgID);

  const teamsQuery = useGetV2ListWorkspaces(
    orgID,
    { detail: "full" },
    { query: { select: okData } },
  );
  const teams = teamsQuery.data;
  const hasSearch = (teams?.length ?? 0) > MAX_TEAMS_WITHOUT_SEARCH;
  const typed = hasSearch ? query.trim() : "";
  const found = matchTeams(teams ?? [], typed, orgName);
  const groups = groupTeams(found, joinedIDs);

  const { mutateAsync: joinTeam } = usePostV2SelfJoinOpenWorkspace({
    mutation: {
      onError: (error) => {
        toast({
          title: "Couldn't join the team",
          description:
            error instanceof Error ? error.message : "Please try again.",
          variant: "destructive",
        });
      },
    },
  });

  function readDialog() {
    // As the list has it now: a change made in the dialog shows in it.
    const team = teams?.find((each) => each.id === opened?.teamID);
    return opened && team ? { kind: opened.kind, team } : null;
  }

  function hasJoined(team: TeamResponse) {
    return team.is_member && joinedIDs.includes(team.id);
  }

  async function join(team: TeamResponse) {
    setJoiningIDs((ids) => [...ids, team.id]);
    try {
      await joinTeam({ orgId: orgID, wsId: team.id });
      setJoinedIDs((ids) => [...ids, team.id]);
      toast({
        title: `You joined ${team.name}`,
        description: "It's with your teams now.",
        variant: "success",
      });
      await refreshTeams(team.id);
    } catch {
      // onError has told them.
    } finally {
      setJoiningIDs((ids) => ids.filter((id) => id !== team.id));
    }
  }

  return {
    avatarUrl: org?.avatarUrl ?? null,
    about: organization?.description?.trim() || null,
    facts: [
      ...(org ? [countLabel(org.memberCount, "member")] : []),
      ...(teams ? [countLabel(teams.length, "team")] : []),
    ],
    ...groups,
    openCount: groups.open.filter((team) => !team.is_member).length,
    isOnlyGeneral: teams?.length === 1,
    isInEveryOpenTeam: !typed && found.length > 1 && !groups.open.length,
    hasSearch,
    query,
    setQuery,
    // What was typed, when no team holds it.
    missed: typed && !found.length ? typed : "",
    whoCanStart: isOrgAdmin ? "" : whoCanStart(members),
    isLoading: teamsQuery.isLoading,
    isError: teamsQuery.isError && !teams,
    refetch: teamsQuery.refetch,
    hasJoined,
    isJoining: (team: TeamResponse) => joiningIDs.includes(team.id),
    join: (team: TeamResponse) => void join(team),
    isOrgAdmin,
    areRightsLoading,
    isNewTeamOpen: isOrgAdmin && isNewTeamOpen,
    newTeamName,
    openNewTeam: (name = "") => {
      setNewTeamName(name);
      setIsNewTeamOpen(true);
    },
    closeNewTeam: () => setIsNewTeamOpen(false),
    canChange,
    dialog: readDialog(),
    openDialog: (kind: TeamDialog, team: TeamResponse) =>
      setOpened({ kind, teamID: team.id }),
    closeDialog: () => setOpened(null),
  };
}

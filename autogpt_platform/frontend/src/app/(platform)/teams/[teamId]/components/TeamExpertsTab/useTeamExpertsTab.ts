"use client";

import { useState } from "react";

import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import {
  describeNeedsFor,
  neededProviders,
} from "@/components/contextual/ExpertConnections/helpers";
import { useTeamConnections } from "@/components/contextual/SharedConnections/useTeamConnections";
import { whoManages } from "@/services/experts/team-managers";
import { useTeamExperts } from "@/services/experts/useTeamExperts";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { firstName } from "../../../people";
import { useTeamRights } from "../../../useTeamRights";

interface Args {
  orgID: string;
  team: TeamResponse;
}

export function useTeamExpertsTab({ orgID, team }: Args) {
  const { experts, permissions, isLoading, isError, retry } = useTeamExperts(
    orgID,
    team.id,
  );
  const canConnect = useTeamRights(orgID).canChange(team);
  const { stoppedPlan } = useOrgWork(orgID);
  const connections = useTeamConnections({
    orgID,
    teamID: team.id,
    experts: [],
  });
  const isReader = permissions?.can_manage === false;
  const { data: members } = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData, enabled: isReader || !canConnect },
  });
  const admins = members?.filter((member) => member.is_admin) ?? [];

  // Whose connections are open, and a new key for each opening.
  const [openedID, setOpenedID] = useState<string | null>(null);
  const [isOpen, setIsOpen] = useState(false);
  const [openings, setOpenings] = useState(0);

  const connected = [...connections.ofTeam, ...connections.ofOrg];
  const areConnectionsKnown = !connections.isLoading && !connections.isError;

  return {
    experts: experts ?? [],
    permissions,
    isLoading,
    isError,
    retry,
    managed: isReader && members ? whoManages(team, members) : null,
    isReadOnly: stoppedPlan !== null,
    needsOf: (expert: TeamExpert) =>
      describeNeedsFor({
        needed: neededProviders(expert),
        connected: connected.map(({ provider }) => provider),
        adminNames: admins.map(firstName),
        // Until it is known what there is and who can help, nobody is told whom
        // to ask.
        canChoose: permissions?.can_manage !== false || !members,
        canConnect: canConnect || !members || !areConnectionsKnown,
      }),
    opened: experts?.find((expert) => expert.id === openedID) ?? null,
    openings,
    isOpen,
    open: (expert: TeamExpert) => {
      setOpenedID(expert.id);
      setOpenings((count) => count + 1);
      setIsOpen(true);
    },
    close: () => setIsOpen(false),
  };
}

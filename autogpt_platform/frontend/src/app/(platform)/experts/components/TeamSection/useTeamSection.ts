import { getLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { useTeamExperts } from "@/services/experts/useTeamExperts";
import {
  type Org,
  type Team,
  useOrgTeamStore,
} from "@/services/org-team/store";
import { sortTeams } from "@/services/org-team/team-order";
import { useState } from "react";

/** The experts of one of the person's teams: the one they work in, until they
 *  pick another here. The pick is this page's own and is gone after it. */
export function useTeamSection(company: Org | null) {
  const allTeams = useOrgTeamStore((state) => state.teams);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  const [pickedID, setPickedID] = useState<string | null>(null);

  const teams = company
    ? sortTeams(
        allTeams.filter((team) => team.orgId === company.id),
        listedTeamIDs ?? [],
      )
    : [];
  const team = company
    ? (teams.find(({ id }) => id === pickedID) ??
      teams.find(({ id }) => id === getLastUsedTeam(company.id)) ??
      teams.find(({ isDefault }) => isDefault) ??
      null)
    : null;

  const { experts, isClosed, isError, ...rest } = useTeamExperts(
    company?.id ?? null,
    team?.id ?? null,
  );

  return {
    ...rest,
    isError,
    experts: experts ?? [],
    teams,
    // The heading comes with the first answer and then stays, since it is
    // where another team is picked.
    team: !isClosed && (experts || isError || pickedID) ? team : null,
    pick: setPickedID,
  };
}

export type TeamSectionState = ReturnType<typeof useTeamSection>;

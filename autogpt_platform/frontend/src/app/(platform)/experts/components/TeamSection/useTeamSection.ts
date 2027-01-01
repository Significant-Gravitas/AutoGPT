import { getLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { useHireTargetStore } from "@/services/experts/hire-target";
import { useTeamExperts } from "@/services/experts/useTeamExperts";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";
import { sortTeams } from "@/services/org-team/team-order";
import { useQueryState } from "nuqs";
import { useEffect, useState } from "react";
import { useFirstTeamWithExperts } from "./useFirstTeamWithExperts";

/** The experts of one of the person's teams: the one they work in, until they
 *  pick another here or come by a link to one. The pick is this page's own and is
 *  gone after it. General gives way to the first team that has experts when the
 *  page opens. */
export function useTeamSection(company: Org | null) {
  const allTeams = useOrgTeamStore((state) => state.teams);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  const areTeamsLoaded = useOrgTeamStore((state) => state.isLoaded);
  const chooseTarget = useHireTargetStore((state) => state.choose);
  const [pickedID, setPickedID] = useState<string | null>(null);
  const [linkedID, setLinkedID] = useQueryState("team");
  // Where it opened in General's place, or General if no team has experts.
  const [openedID, setOpenedID] = useState<string | null>(null);

  const teams = company
    ? sortTeams(
        allTeams.filter((team) => team.orgId === company.id),
        listedTeamIDs ?? [],
      )
    : [];
  // Of another organization, or one the person has left. An organization always
  // has a team, so with none its teams aren't known.
  const isLinkLost =
    areTeamsLoaded &&
    linkedID !== null &&
    teams.length > 0 &&
    !teams.some(({ id }) => id === linkedID);
  useEffect(() => {
    if (isLinkLost) void setLinkedID(null);
  }, [isLinkLost, setLinkedID]);

  // Picking another ends the link, so the link is always the later one.
  const picked = teams.find(({ id }) => id === (linkedID ?? pickedID));
  const home =
    teams.find(({ id }) => id === (company && getLastUsedTeam(company.id))) ??
    teams.find(({ isDefault }) => isDefault);
  const isOnGeneral = !picked && home?.isDefault === true;
  const opened = teams.find(({ id }) => id === openedID);
  const isOpening = isOnGeneral && !opened;
  const first = useFirstTeamWithExperts(teams, isOpening && areTeamsLoaded);
  if (isOpening && areTeamsLoaded && !first.isLooking) {
    setOpenedID((first.team ?? home).id);
  }
  const team = picked ?? (isOnGeneral ? opened : home) ?? null;

  const { experts, isClosed, isError, ...rest } = useTeamExperts(
    company?.id ?? null,
    team?.id ?? null,
  );

  return {
    ...rest,
    isError,
    /** The teams or this one's experts are on their way, or didn't load: nobody
     *  can say yet whether one of them is searched for. */
    isUnknown:
      company !== null &&
      (!areTeamsLoaded ||
        isOpening ||
        (team !== null && !isClosed && experts === null)),
    experts: experts ?? [],
    teams,
    // The heading comes with the first answer and then stays, since it is
    // where another team is picked.
    team: !isClosed && (experts || isError || picked) ? team : null,
    pick: (teamID: string) => {
      setPickedID(teamID);
      if (linkedID !== null) void setLinkedID(null);
    },
    /** The Marketplace then hires for the team shown here, if the person chose it
     *  and may. Otherwise it starts as it always does. */
    chooseHire: () => {
      if (!company || !team || team.isDefault || isClosed) return;
      if (isOnGeneral) return;
      // Not known yet whether they may: the Marketplace finds out.
      const mayHire = rest.permissions?.can_manage ?? true;
      if (mayHire) chooseTarget({ orgID: company.id, ids: [team.id] });
    },
  };
}

export type TeamSectionState = ReturnType<typeof useTeamSection>;

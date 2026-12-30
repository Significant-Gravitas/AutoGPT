import { useOrgTeamStore } from "@/services/org-team/store";
import { sortTeams } from "./listedTeams";
import {
  getActionLine,
  getCompanyWideDetail,
  type TeamAction,
} from "./teamActions";
import { useCanAddCompanyWide } from "./useCanAddCompanyWide";
import type { useCreateTeamSelection } from "./useCreateTeamSelection";
import { useLeftTeamName } from "./useLeftTeamName";
import { findWorkPlace } from "./workPlace";

interface Args {
  action: TeamAction;
  selection: Pick<
    ReturnType<typeof useCreateTeamSelection>,
    "teamId" | "hasTeams"
  >;
  hasLine: boolean;
}

export function useTeamActionButton({ action, selection, hasLine }: Args) {
  const { teamId, hasTeams } = selection;
  const orgs = useOrgTeamStore((state) => state.orgs);
  const allTeams = useOrgTeamStore((state) => state.teams);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  // A folder is the person's own, so none is for the whole company.
  const canAddCompanyWide = useCanAddCompanyWide(
    hasTeams && action !== "folder",
  );
  const teams = allTeams.filter((team) => team.orgId === activeOrgID);
  const place = hasTeams
    ? findWorkPlace({ orgs, teams }, activeOrgID, teamId)
    : null;
  const leftTeamName = useLeftTeamName(
    hasLine && place?.team?.isDefault === true,
  );
  const organization = orgs.find((org) => org.id === activeOrgID);
  const organizationName = organization?.name ?? "";

  function getLine() {
    if (!place || !hasLine) return null;
    if (leftTeamName !== null) {
      return `You are no longer in ${leftTeamName}, so this goes to ${place.name}.`;
    }
    return getActionLine(action, place, organization?.memberCount ?? 0);
  }

  return {
    place,
    teams: sortTeams(teams, listedTeamIDs ?? []),
    organizationName,
    companyWideDetail: canAddCompanyWide
      ? getCompanyWideDetail(organizationName)
      : undefined,
    line: getLine(),
  };
}

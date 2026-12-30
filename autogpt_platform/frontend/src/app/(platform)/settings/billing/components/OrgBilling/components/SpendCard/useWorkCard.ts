import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

import { useOrgTeams } from "../../../../useOrgTeams";
import { useSpendDays } from "../../../../useSpendDays";
import { useSpendOfDays } from "../../../../useSpendOfDays";
import { teamsOf } from "./spend-scope";

export function useWorkCard(orgName: string) {
  const spendDays = useSpendDays(orgName);
  const { describeTeam } = useOrgTeams();
  const usage = useSpendOfDays({ spendDays, rowsOf: yourTeams });
  return {
    spendDays,
    describeTeam,
    usage,
    rows: usage.spend ? yourTeams(usage.spend) : [],
  };
}

function yourTeams(spend: OrgSpend) {
  return teamsOf(spend.teams, (person) => person.is_you);
}

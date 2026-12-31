import { useState } from "react";

import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

import { useOrgTeams } from "../../../../useOrgTeams";
import { useSpendDays } from "../../../../useSpendDays";
import { useSpendOfDays } from "../../../../useSpendOfDays";
import { teamsOf } from "./spend-scope";

export function useWorkCard(orgName: string) {
  const spendDays = useSpendDays(orgName);
  const { describeTeam } = useOrgTeams();
  const usage = useSpendOfDays({ spendDays, rowsOf: yourTeams });

  // Who the server takes the viewer for. The page's own idea is another one
  // while staff look at it for a customer. Known once, it stays while other
  // days are read.
  const foundID = yourID(usage.spend) ?? yourID(usage.everSpend);
  const [viewerID, setViewerID] = useState(foundID);
  if (foundID && foundID !== viewerID) setViewerID(foundID);

  return {
    viewerID,
    spendDays,
    describeTeam,
    usage,
    rows: usage.spend ? yourTeams(usage.spend) : [],
  };
}

// Null where their work never used anything, or that can't be read.
function yourID(spend: OrgSpend | null) {
  const you = spend?.teams
    .flatMap((team) => team.people)
    .find((person) => person.is_you);
  return you?.user_id ?? null;
}

function yourTeams(spend: OrgSpend) {
  return teamsOf(spend.teams, (person) => person.is_you);
}

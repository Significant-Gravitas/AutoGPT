import { startOfMonth } from "date-fns";
import { parseAsString, useQueryState } from "nuqs";

import { useNowMinute } from "@/hooks/useNowMinute";
import { useOrgTeamStore } from "@/services/org-team/store";

import {
  managedTeams,
  wholeTeams,
} from "../../../billing/components/OrgBilling/components/SpendCard/spend-scope";
import type { BillingSide } from "../../../billing/components/OrgBilling/helpers";
import { useOrgSpend } from "../../../billing/useOrgSpend";
import { useOrgTeams } from "../../../billing/useOrgTeams";

export function useOrgSpendPage() {
  const orgName = useOrgTeamStore(
    (state) =>
      state.orgs.find((org) => org.id === state.activeOrgID)?.name ??
      "Your organization",
  );
  const { teams } = useOrgTeams();
  const month = useOrgSpend({ from: startOfMonth(useNowMinute()) });
  const [tab, setTab] = useQueryState("tab", parseAsString);
  // The server's word on whose spend this person sees.
  const view = month.data?.view;

  return {
    orgName,
    isLoading: month.isLoading,
    isError: month.data === undefined,
    retry: () => void month.refetch(),
    seesEverything: view === "org" || view === "billing",
    managedTeams:
      month.data && view === "teams"
        ? managedTeams(teams, wholeTeams(month.data))
        : null,
    side: (tab === "you" ? "you" : "org") as BillingSide,
    setSide: (side: string) => void setTab(side === "you" ? "you" : null),
  };
}

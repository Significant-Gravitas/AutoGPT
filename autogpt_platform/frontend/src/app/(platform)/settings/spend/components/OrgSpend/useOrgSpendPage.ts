import { parseAsString, useQueryState } from "nuqs";

import { useOrgTeamStore } from "@/services/org-team/store";

import type { BillingSide } from "../../../billing/components/OrgBilling/helpers";
import { useManagedTeams } from "../../../billing/useManagedTeams";
import { useSpendPart } from "../../../billing/useSpendPart";

export function useOrgSpendPage() {
  const orgName = useOrgTeamStore(
    (state) =>
      state.orgs.find((org) => org.id === state.activeOrgID)?.name ??
      "Your organization",
  );
  // No plan has a say here.
  const spend = useSpendPart({ plan: undefined, isPlanLoading: false });
  const { managedTeams, isManagingKnown } = useManagedTeams(spend);
  const [tab, setTab] = useQueryState("tab", parseAsString);
  // The server's word on whose spend this person sees.
  const view = spend.month?.view;

  return {
    orgName,
    isLoading: !isManagingKnown,
    isError: spend.month === undefined,
    retry: spend.retryMonth,
    seesEverything: view === "org" || view === "billing",
    managedTeams,
    side: (tab === "you" ? "you" : "org") as BillingSide,
    setSide: (side: string) => void setTab(side === "you" ? "you" : null),
  };
}

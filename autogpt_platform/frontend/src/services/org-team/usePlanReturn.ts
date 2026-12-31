import { type QueryClient, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";

import { getGetV2GetCopilotUsageQueryKey } from "@/app/api/__generated__/endpoints/chat/chat";
import {
  getGetV2GetOrganizationPlanStatusQueryKey,
  useGetV2GetOrganizationPlan,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";

import {
  hasStopped,
  msUntilPlanReturns,
  type StoppedPlan,
} from "./plan-status";
import { useOrgTeamStore } from "./store";

// The plans this page has seen stopped, by organization: one record for the
// frame's watch and Home's, so that a return is told once.
const stoppedPlans = new WeakMap<
  QueryClient,
  Map<string, StoppedPlan["state"]>
>();

function getStoppedPlans(queryClient: QueryClient) {
  const known = stoppedPlans.get(queryClient) ?? new Map();
  stoppedPlans.set(queryClient, known);
  return known;
}

// Tells the person once that a company's plan is back, whatever page is open:
// it had stopped when they looked, and work can start again. Everything that
// was off for it is asked for again.
export function usePlanReturn(organizationID: string | null) {
  const queryClient = useQueryClient();
  const { isPaymentEnabled } = usePlatformPayment();
  const organization = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === organizationID && !org.isPersonal),
  );
  const { data: plan } = useGetV2GetOrganizationPlan(organizationID ?? "", {
    request: getTenantRequestInit(organizationID, null),
    query: {
      enabled: isPaymentEnabled && organization !== undefined,
      select: okData,
      refetchInterval: (query) => {
        const response = query.state.data;
        return msUntilPlanReturns(response ? okData(response) : undefined);
      },
    },
  });
  const orgName = organization?.name;

  useEffect(() => {
    if (!plan || !orgName) return;
    const stopped = getStoppedPlans(queryClient);
    if (hasStopped(plan)) {
      stopped.set(plan.org_id, plan.state);
      return;
    }
    const was = stopped.get(plan.org_id);
    if (!was) return;
    stopped.delete(plan.org_id);
    toast({ ...getReturnCopy(was, orgName), variant: "success" });
    for (const queryKey of [
      getGetV2GetCopilotUsageQueryKey(),
      getGetV2GetOrganizationPlanStatusQueryKey(plan.org_id),
    ]) {
      void queryClient.invalidateQueries({ queryKey });
    }
  }, [plan, orgName, queryClient]);
}

function getReturnCopy(was: StoppedPlan["state"], orgName: string) {
  return was === "ended"
    ? {
        title: `${orgName}'s plan was renewed`,
        description: "Everything works again.",
      }
    : {
        title: `${orgName} has a plan`,
        description: "Chats and workflows are on.",
      };
}

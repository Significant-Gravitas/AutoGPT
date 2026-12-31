import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";

import { getGetV2GetCopilotUsageQueryKey } from "@/app/api/__generated__/endpoints/chat/chat";
import { toast } from "@/components/molecules/Toast/use-toast";
import { hasNoPlan } from "@/services/org-team/plan-status";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { usePlanReturn } from "@/services/org-team/usePlanReturn";

import type { PlanNotice } from "./helpers";
import { usePlanCardStore } from "./planCardStore";

interface Args {
  /** The organization the new chat runs in. */
  organizationId: string | null;
  /** That organization has no plan in effect, and the chat needs one. */
  needsPlan: boolean;
  /** Whether it needs one isn't known yet. */
  isUsageLoading: boolean;
}

// What Home says of the organization's plan: its card while the plan keeps the
// message box off. A chat on the person's own AI connection needs no plan, so
// a missing or canceled one says nothing there.
export function useHomePlan({
  organizationId,
  needsPlan,
  isUsageLoading,
}: Args) {
  const queryClient = useQueryClient();
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const {
    status,
    isLoading: isStatusLoading,
    refetch: refetchStatus,
  } = useOrgPlanStatus(organizationId);
  const {
    plan,
    orgName,
    isLoading: isPlanLoading,
    retry: refetchPlan,
  } = useOrgPlan(organizationId);
  // The app's frame watches the open organization. A chat can start in another.
  usePlanReturn(organizationId === activeOrgID ? null : organizationId);

  const isEnded = status?.state === "ended";
  const mayBeMissing = needsPlan && !isEnded;

  function getNotice(): PlanNotice | null {
    if (status && isEnded) {
      return {
        kind: "ended",
        organizationId: status.org_id,
        orgName: status.org_name,
        ownerName: status.owner_name,
        canRenew: status.can_renew,
        endsAt: status.ends_at ?? null,
      };
    }
    if (!mayBeMissing || !plan || !hasNoPlan(plan)) return null;
    return {
      kind: plan.state === "canceled" ? "canceled" : "none",
      organizationId: plan.org_id,
      orgName,
      ownerName: plan.owner_name,
      canRenew: plan.can_renew,
      endsAt: null,
    };
  }
  const notice = getNotice();

  // The usage is what turns the message box off. When it still asks for a plan
  // that is there, it is read once more, and what it says then stands.
  const isUsageBehind =
    mayBeMissing && (plan?.state === "active" || plan?.state === "grace");
  const [hasReadUsageAgain, setHasReadUsageAgain] = useState(false);
  useEffect(() => {
    if (!isUsageBehind) return;
    let isCurrent = true;
    void queryClient
      .invalidateQueries({ queryKey: getGetV2GetCopilotUsageQueryKey() })
      .then(() => {
        if (isCurrent) setHasReadUsageAgain(true);
      });
    return () => {
      isCurrent = false;
      setHasReadUsageAgain(false);
    };
  }, [isUsageBehind, organizationId, queryClient]);

  // Without a plan the usage says whether the chat needs one.
  const isCardUnknown =
    isStatusLoading ||
    isPlanLoading ||
    (!!plan && hasNoPlan(plan) && isUsageLoading);
  const isCardShown = notice !== null || (isCardUnknown ? null : false);
  useEffect(() => {
    usePlanCardStore.setState({ isShown: isCardShown });
    return () => usePlanCardStore.setState({ isShown: null });
  }, [isCardShown]);

  /** Whether the plan could be read again. */
  async function checkAgain() {
    const reads = await Promise.all([refetchStatus(), refetchPlan()]);
    if (!reads.some((read) => read.isError)) return true;
    toast({
      title: "Couldn't check the plan",
      description: "Please try again.",
      variant: "destructive",
    });
    return false;
  }

  return {
    status,
    notice,
    // Which of the two notices to show, if any, isn't known yet.
    isUnsettled:
      (mayBeMissing && isPlanLoading) || (isUsageBehind && !hasReadUsageAgain),
    checkAgain,
  };
}

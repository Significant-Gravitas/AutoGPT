import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";

import { getGetV2GetCopilotUsageQueryKey } from "@/app/api/__generated__/endpoints/chat/chat";
import {
  getGetV2GetOrganizationPlanQueryKey,
  getV2GetOrganizationPlan,
  useGetV2GetOrganizationPlan,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { msUntilPlanStatusChanges } from "@/services/org-team/plan-status";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";

import { getReturnCopy, type PlanNoticeKind } from "./helpers";

interface Args {
  /** The organization the new chat runs in. */
  organizationId: string | null;
  /** That organization has no plan in effect, and the chat needs one. */
  needsPlan: boolean;
}

function isPlanInEffect(state: string | null | undefined) {
  return state === "active" || state === "grace";
}

// What Home says of the organization's plan. "ended" is for everyone. "missing"
// is for those who can ask AutoGPT for one: whoever can't, and a plan that was
// canceled, keep the usage notice.
export function useHomePlan({ organizationId, needsPlan }: Args) {
  const queryClient = useQueryClient();
  const { status, refetch: refetchStatus } = useOrgPlanStatus(organizationId);
  const request = getTenantRequestInit(organizationId, null);
  const isEnded = status?.state === "ended";
  const mayBeMissing = needsPlan && !isEnded && status?.can_renew === true;
  const plan = useGetV2GetOrganizationPlan(organizationId ?? "", {
    request,
    query: {
      enabled: mayBeMissing,
      select: okData,
      refetchInterval: msUntilPlanStatusChanges(null),
    },
  });
  const isInEffect = isPlanInEffect(plan.data?.state);
  const isMissing = mayBeMissing && plan.data?.state === "none";
  const kind: PlanNoticeKind | null = isEnded
    ? "ended"
    : isMissing
      ? "missing"
      : null;

  // The usage is what turns the message box off. When it still asks for a plan
  // that is there, it is read once more, and what it says then stands.
  const isUsageBehind = mayBeMissing && isInEffect;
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

  // The notice goes by itself once staff have set the plan up, whether the
  // person asked again or the page did. It can go for other reasons too, such
  // as another AI connection, so the plan itself says whether it is back.
  const shown = useRef<{ kind: PlanNoticeKind; organizationId: string } | null>(
    null,
  );
  useEffect(() => {
    if (!status) return;
    if (kind) {
      shown.current = { kind, organizationId: status.org_id };
      return;
    }
    const before = shown.current;
    if (before?.organizationId !== status.org_id) return;
    shown.current = null;
    void tellIfBack(before.kind, status.org_id, status.org_name);

    async function tellIfBack(
      was: PlanNoticeKind,
      orgId: string,
      orgName: string,
    ) {
      void queryClient.invalidateQueries({
        queryKey: getGetV2GetCopilotUsageQueryKey(),
      });
      const response = await queryClient
        .fetchQuery({
          queryKey: getGetV2GetOrganizationPlanQueryKey(orgId),
          queryFn: () =>
            getV2GetOrganizationPlan(orgId, getTenantRequestInit(orgId, null)),
          staleTime: 0,
          // This is the only read that can say so, and `fetchQuery` asks once.
          retry: 3,
        })
        .catch(() => null);
      const state = response && okData(response)?.state;
      if (!isPlanInEffect(state)) return;
      toast({ ...getReturnCopy(was, orgName), variant: "success" });
    }
  }, [kind, status, queryClient]);

  /** Whether the plan could be read again. */
  async function checkAgain() {
    const reads = await Promise.all([
      refetchStatus(),
      ...(isMissing ? [plan.refetch()] : []),
    ]);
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
    notice: status && kind ? { kind, status } : null,
    // Which of the two notices to show, if any, isn't known yet.
    isUnsettled:
      (mayBeMissing && plan.isLoading) || (isUsageBehind && !hasReadUsageAgain),
    checkAgain,
  };
}

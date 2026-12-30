import { useTeamPlan } from "@/app/(platform)/settings/billing/components/SubscriptionTab/TeamPlan/useTeamPlan";
import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useIsBillingEnabled } from "@/hooks/useIsBillingEnabled";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import type { Org } from "@/services/org-team/store";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { needsPlanToInvite, planLine, roleOf, sheetLine } from "./helpers";

/** What the person is in the organization, its plan, and what they can
 *  do there. */
export function useOrganizationFacts(org: Org) {
  const { user } = useAuth();
  const isBillingEnabled = useIsBillingEnabled();
  const { plan, isLoading: isPlanLoading } = useTeamPlan(org.id);
  const { status, isLoading: isStatusLoading } = useOrgPlanStatus(org.id);
  const endsSoonAt =
    status?.state === "ending" ? (status.ends_at ?? null) : null;
  const { data: members, isLoading: isRoleLoading } =
    useGetV2ListOrganizationMembers(org.id, {
      request: getTenantRequestInit(org.id, null),
      query: { select: okData },
    });

  const member = members?.find(({ user_id }) => user_id === user?.id);
  const canInvite = Boolean(member?.is_owner || member?.is_admin);
  const standing = { plan, endsSoonAt, memberCount: org.memberCount };
  return {
    role: member ? roleOf(member) : null,
    isRoleLoading,
    planLine: planLine(standing),
    sheetLine: sheetLine(standing, member),
    isPlanLoading: isPlanLoading || isStatusLoading,
    canInvite,
    isInviteOff: canInvite && needsPlanToInvite(plan, status),
    canManageBilling:
      !canInvite && isBillingEnabled && Boolean(member?.is_billing_manager),
  };
}

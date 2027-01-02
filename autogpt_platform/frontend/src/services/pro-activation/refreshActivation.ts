import type { FetchQueryOptions, QueryClient } from "@tanstack/react-query";
import { getOrganizationUsageQueryKey } from "@/app/(platform)/copilot/components/UsageLimits/useCopilotUsage";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";

import {
  getGetTrialsGetTrialStatusQueryKey,
  getTrialsGetTrialStatus,
} from "@/app/api/__generated__/endpoints/trials/trials";
import {
  getGetSubscriptionStatusQueryKey,
  getSubscriptionStatus,
} from "@/app/api/__generated__/endpoints/credits/credits";
import {
  getGetV2GetCopilotUsageQueryKey,
  getV2GetCopilotUsage,
  type getV2GetCopilotUsageResponse,
} from "@/app/api/__generated__/endpoints/chat/chat";

export async function refreshActivation(
  client: QueryClient,
  userID: string,
  expectedPlan?: "PRO" | "MAX",
) {
  const keys = [
    getGetTrialsGetTrialStatusQueryKey(),
    getGetSubscriptionStatusQueryKey(),
    getGetV2GetCopilotUsageQueryKey(),
  ];
  const personalUsage = personalUsageQuery();
  await Promise.all(keys.map((queryKey) => client.cancelQueries({ queryKey })));
  await Promise.all(
    keys.map((queryKey) =>
      client.invalidateQueries({ queryKey, refetchType: "none" }),
    ),
  );
  const [trial, subscription, usage] = await Promise.all([
    client.fetchQuery({
      queryKey: [...keys[0], userID],
      queryFn: ({ signal }) =>
        ownedResponse(() => getTrialsGetTrialStatus({ signal }), userID),
      staleTime: 0,
    }),
    client.fetchQuery({
      queryKey: keys[1],
      queryFn: ({ signal }) =>
        ownedResponse(() => getSubscriptionStatus({ signal })),
      staleTime: 0,
    }),
    client.fetchQuery({ ...personalUsage, staleTime: 0 }),
  ]);
  if (
    trial.status !== 200 ||
    subscription.status !== 200 ||
    usage.status !== 200 ||
    trial.data.active ||
    !["PRO", "MAX"].includes(subscription.data.tier ?? "") ||
    usage.data.tier !== subscription.data.tier ||
    (expectedPlan != null && subscription.data.tier !== expectedPlan)
  )
    throw new Error("Your plan and allowance are still being refreshed");
  // A chat on screen keeps its own copy of the usage (`useCopilotUsage`).
  await client.refetchQueries({
    queryKey: keys[2],
    type: "active",
    stale: true,
  });
  return subscription.data.tier === "MAX" ? "MAX" : "PRO";
}

// The plan is the person's own, so the usage it changes is their personal
// organization's, even while they start it from a team.
function personalUsageQuery(): FetchQueryOptions<getV2GetCopilotUsageResponse> {
  const state = useOrgTeamStore.getState();
  if (!isTeamOrgActive(state))
    return {
      queryKey: getGetV2GetCopilotUsageQueryKey(),
      queryFn: ({ signal }) =>
        ownedResponse(() => getV2GetCopilotUsage({ signal })),
    };
  return {
    queryKey: getOrganizationUsageQueryKey(state.personalOrgID),
    queryFn: ({ signal }) =>
      ownedResponse(() =>
        getV2GetCopilotUsage({
          ...getTenantRequestInit(state.personalOrgID, null),
          signal,
        }),
      ),
  };
}

async function ownedResponse<T>(
  request: () => Promise<T>,
  expectedUserID?: string,
) {
  const userID = expectedUserID ?? useAuthStore.getState().user?.id;
  if (!userID || useAuthStore.getState().user?.id !== userID)
    throw new Error("Account changed during activation");
  const result = await request();
  if (useAuthStore.getState().user?.id !== userID)
    throw new Error("Account changed during activation");
  return result;
}

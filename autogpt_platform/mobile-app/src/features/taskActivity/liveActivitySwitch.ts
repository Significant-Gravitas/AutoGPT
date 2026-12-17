import { type QueryClient, type QueryStatus, useQuery } from "@tanstack/react-query";

import { getPlatformConfig, type PlatformConfig } from "@/lib/api/billing";

// The server turns lock screen tasks on once it holds an APNs key; until then
// nothing could update or end them, so the app starts none.

export const liveActivityKeys = {
  config: ["platform-config", "live-activities"] as const,
};

const STALE_MS = 5 * 60_000;

/** Whether lock screen tasks are on; still loading or a failed request counts as off. */
export function useLiveActivitiesOn() {
  const query = useQuery({
    queryKey: liveActivityKeys.config,
    queryFn: ({ signal }) => getPlatformConfig({ signal }),
    staleTime: STALE_MS,
  });
  return isOn(query.status, query.data);
}

/** The same answer, read once, e.g. as a message goes out. */
export function liveActivitiesOnNow(queryClient: QueryClient) {
  const state = queryClient.getQueryState<PlatformConfig>(liveActivityKeys.config);
  return isOn(state?.status, state?.data);
}

function isOn(status: QueryStatus | undefined, config: PlatformConfig | undefined) {
  return status === "success" && config?.live_activities_enabled === true;
}

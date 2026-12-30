import { useGetV2ListGrantsSharedWithMyTeams } from "@/app/api/__generated__/endpoints/grants/grants";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import { useBuilderTenantScope } from "./useBuilderTenantScope";

/**
 * The share that opens the builder's workflow to the team it's open in, if
 * one does. It only decides what the builder offers: the server checks the
 * share again on every read and run.
 */
export function useGraphShare() {
  const { organizationId, teamId, isReady } = useBuilderTenantScope();
  const [{ flowID, flowVersion }] = useQueryStates({
    flowID: parseAsString,
    flowVersion: parseAsInteger,
  });
  const organizations = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  const mayBeShared = Boolean(flowID && organizationId && teamId && isReady);
  const isEnabled = mayBeShared && organizations.enabled;

  const {
    data: share,
    isPending,
    isError,
    refetch,
  } = useGetV2ListGrantsSharedWithMyTeams(organizationId ?? "", {
    query: {
      enabled: isEnabled,
      select: (res) =>
        (res.data as ReceivedGrantResponse[]).find(
          (grant) =>
            grant.agent_graph_id === flowID && grant.principal_id === teamId,
        ) ?? null,
    },
    request: getTenantRequestInit(organizationId, teamId, isReady),
  });

  return {
    share: isEnabled ? (share ?? null) : null,
    // The server runs only the version shared, or the latest if it follows it.
    coversVersion:
      !!share &&
      (share.follow_latest ||
        flowVersion === null ||
        flowVersion === share.agent_graph_version),
    isCheckingShare:
      mayBeShared && (!organizations.ready || (isEnabled && isPending)),
    // Unknown, which isn't the same as not shared.
    hasShareError: isEnabled && isError && share === undefined,
    retryShare: () => void refetch(),
  };
}

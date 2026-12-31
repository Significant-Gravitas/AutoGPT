import {
  getGetV1GetSpecificGraphQueryKey,
  useGetV1GetSpecificGraph,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import { GraphModel } from "@/app/api/__generated__/models/graphModel";
import { OwnerType } from "@/app/api/__generated__/models/ownerType";
import { useCanAddCompanyWide } from "@/components/contextual/TeamPicker/useCanAddCompanyWide";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { useBuilderTenantScope } from "./useBuilderTenantScope";
import { retryUnlessClientError } from "../helpers/graphLoadError";
import { canEditGraph } from "../helpers/graphOwnership";

// Read-only detection is a UX affordance only — the backend is the security
// boundary and already rejects mutations (save, etc.) from non-owners. This
// hook just hides controls that would otherwise fail silently.
export function useIsReadOnlyGraph() {
  const { user, isUserLoading } = useAuth();
  const tenantScope = useBuilderTenantScope();

  const [{ flowID, flowVersion }] = useQueryStates({
    flowID: parseAsString,
    flowVersion: parseAsInteger,
  });

  // Mirror useFlow's query (same key incl. version) so React Query serves both
  // from one cache entry and ownership reflects the version actually being
  // viewed, not just the latest.
  const { data: graph, isError: isGraphError } = useGetV1GetSpecificGraph(
    flowID ?? "",
    flowVersion !== null ? { version: flowVersion } : {},
    {
      query: {
        select: (res) => res.data as GraphModel,
        enabled: !!flowID && tenantScope.isReady,
        queryKey: getTeamScopedQueryKey(
          getGetV1GetSpecificGraphQueryKey(
            flowID ?? "",
            flowVersion !== null ? { version: flowVersion } : {},
          ),
          tenantScope.organizationId,
          tenantScope.teamId,
        ),
        retry: retryUnlessClientError,
      },
      request: getTenantRequestInit(
        tenantScope.organizationId,
        tenantScope.teamId,
        tenantScope.isReady,
      ),
    },
  );

  // A company-wide workflow comes whole to every member, also to one who may
  // not change it.
  const companyWideIn =
    graph?.owner_type === OwnerType.ORG
      ? (graph.organization_id ?? null)
      : null;
  const companyWide = useCanAddCompanyWide(
    companyWideIn !== null,
    companyWideIn,
  );
  const companyName = useOrgTeamStore(
    (state) => state.orgs.find((org) => org.id === companyWideIn)?.name ?? null,
  );

  // Wait for both the graph and the auth state to resolve before deciding, so
  // the banner doesn't flicker for owners during initial mount. Once resolved,
  // anyone who isn't the confirmed owner (including a logged-out viewer) is
  // read-only — failing safe toward read-only rather than toward editable. A
  // fetch failure also fails safe to read-only, so a graph that couldn't load
  // never falls into the fully-editable "new agent" state. A refetch that fails
  // (window focus, a network blip) keeps the graph it had, so it changes none.
  const isUnreadable = !!flowID && isGraphError && !graph;
  const isSomeoneElses =
    !!graph && !isUserLoading && (!user || !canEditGraph(graph, user.id));

  return {
    isReadOnly: isUnreadable || isSomeoneElses || companyWide.isRefused,
    /** The company whose owner and admins alone may change this workflow. */
    keptBy: companyWide.isRefused ? companyName : null,
  };
}

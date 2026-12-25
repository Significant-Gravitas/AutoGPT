import {
  useGetV2GetSpecificAgent,
  useGetV2ListStoreAgents,
} from "@/app/api/__generated__/endpoints/store/store";
import { MarketplaceAgentPageParams } from "../../agent/[creator]/[slug]/page";
import {
  getGetV2GetAgentByStoreIdQueryKey,
  useGetV2GetAgentByStoreId,
} from "@/app/api/__generated__/endpoints/library/library";
import { StoreAgentsResponse } from "@/app/api/__generated__/models/storeAgentsResponse";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";

export const useMainAgentPage = ({
  params,
}: {
  params: MarketplaceAgentPageParams;
}) => {
  const creator_lower = params.creator.toLowerCase();
  const { user } = useAuth();
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const activeTeamID = useOrgTeamStore((state) => state.activeTeamID);
  const isOrgTeamLoaded = useOrgTeamStore(isWorkspaceOpen);
  const {
    data: agent,
    isLoading: isAgentLoading,
    isError: isAgentError,
  } = useGetV2GetSpecificAgent(creator_lower, params.slug);
  const {
    data: otherAgents,
    isLoading: isOtherAgentsLoading,
    isError: isOtherAgentsError,
  } = useGetV2ListStoreAgents(
    { creator: creator_lower },
    {
      query: {
        select: (x) => {
          return x.data as StoreAgentsResponse;
        },
      },
    },
  );
  const {
    data: similarAgents,
    isLoading: isSimilarAgentsLoading,
    isError: isSimilarAgentsError,
  } = useGetV2ListStoreAgents(
    { search_query: params.slug.replace(/-/g, " ") },
    {
      query: {
        select: (x) => {
          return x.data as StoreAgentsResponse;
        },
      },
    },
  );
  const {
    data: libraryAgent,
    isLoading: isLibraryAgentLoading,
    isError: isLibraryAgentError,
  } = useGetV2GetAgentByStoreId(okData(agent)?.active_version_id ?? "", {
    request: getTenantRequestInit(activeOrgID, activeTeamID, isOrgTeamLoaded),
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2GetAgentByStoreIdQueryKey(
          okData(agent)?.active_version_id ?? "",
        ),
        activeOrgID,
        activeTeamID,
      ),
      select: (x) => {
        return x.data as LibraryAgent;
      },
      enabled: !!user && !!okData(agent)?.active_version_id && isOrgTeamLoaded,
    },
  });

  // The listing renders without waiting for the Library: the lookup waits for
  // the workspace, and the page may already be on screen when it starts. Only
  // the actions that depend on it wait for it.
  const isLoading =
    isAgentLoading || isOtherAgentsLoading || isSimilarAgentsLoading;
  const isLibraryAgentPending =
    !!user &&
    !!okData(agent)?.active_version_id &&
    (!isOrgTeamLoaded || isLibraryAgentLoading);

  const hasError =
    isAgentError ||
    isOtherAgentsError ||
    isSimilarAgentsError ||
    isLibraryAgentError;

  return {
    agent,
    otherAgents,
    similarAgents,
    libraryAgent,
    isLibraryAgentPending,
    isLoading,
    hasError,
    user,
  };
};

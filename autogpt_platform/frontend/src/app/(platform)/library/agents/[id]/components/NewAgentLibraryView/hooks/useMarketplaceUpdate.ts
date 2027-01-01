import type { StoreSubmission } from "@/app/api/__generated__/models/storeSubmission";
import {
  useGetV2GetSpecificAgent,
  useGetV2ListMySubmissions,
  getGetV2ListMySubmissionsQueryKey,
} from "@/app/api/__generated__/endpoints/store/store";
import {
  usePatchV2UpdateLibraryAgent,
  getGetV2GetLibraryAgentQueryKey,
} from "@/app/api/__generated__/endpoints/library/library";
import { useToast } from "@/components/molecules/Toast/use-toast";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { useQueryClient } from "@tanstack/react-query";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { okData } from "@/app/api/helpers";
import * as React from "react";
import { useState } from "react";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";

interface UseMarketplaceUpdateProps {
  agent: LibraryAgent | null | undefined;
}

export function useMarketplaceUpdate({ agent }: UseMarketplaceUpdateProps) {
  const [modalOpen, setModalOpen] = useState(false);
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const user = useAuthStore((state) => state.user);
  const organizationId = agent?.organization_id ?? null;
  const teamId = agent?.team_id ?? null;
  const submissionParams = { page: 1, page_size: 50 };

  // Get marketplace data if agent has marketplace listing
  const { data: storeAgentData } = useGetV2GetSpecificAgent(
    agent?.marketplace_listing?.creator.slug || "",
    agent?.marketplace_listing?.slug || "",
    {},
    {
      query: {
        enabled: !!(
          agent?.marketplace_listing?.creator.slug &&
          agent?.marketplace_listing?.slug
        ),
      },
    },
  );

  // Get user's submissions - only fetch if user is the creator
  const { data: submissionsData, isLoading: isSubmissionsLoading } =
    useGetV2ListMySubmissions(submissionParams, {
      query: {
        // Only fetch if user is the creator
        enabled: !!(user?.id && agent?.can_access_graph),
        queryKey: getTeamScopedQueryKey(
          getGetV2ListMySubmissionsQueryKey(submissionParams),
          organizationId,
          teamId,
        ),
      },
      request: getTenantRequestInit(organizationId, teamId),
    });

  const updateToLatestMutation = usePatchV2UpdateLibraryAgent({
    mutation: {
      onError: (err) => {
        toast({
          title: "Update Failed",
          // The server's words where they are for the person: they may not, or
          // it changed at the same moment.
          description:
            err instanceof ApiError && [403, 409].includes(err.status)
              ? err.message
              : "Failed to update workflow to latest version",
          variant: "destructive",
        });
        console.error("Failed to update agent:", err);
      },
      onSuccess: () => {
        toast({
          title: "Workflow Updated",
          description: "Workflow updated to latest version successfully",
        });
        // Invalidate to get the updated agent data from the server
        if (agent?.id) {
          queryClient.invalidateQueries({
            queryKey: getTeamScopedQueryKey(
              getGetV2GetLibraryAgentQueryKey(agent.id),
              organizationId,
              teamId,
            ),
          });
        }
      },
    },
    request: getTenantRequestInit(organizationId, teamId),
  });

  // Check if marketplace has a newer version than user's current version
  const marketplaceUpdateInfo = React.useMemo(() => {
    const storeAgent = okData(storeAgentData);

    if (!agent || isSubmissionsLoading) {
      return {
        hasUpdate: false,
        latestVersion: undefined,
        isUserCreator: false,
        hasPublishUpdate: false,
      };
    }

    const isUserCreator = !!(agent?.can_access_graph && user?.id);

    const agentSubmissions =
      okData(submissionsData)?.submissions.filter(
        (submission: StoreSubmission) =>
          submission.graph_id === agent.graph_id &&
          (submission.organization_id ?? null) === organizationId &&
          (submission.team_id ?? null) === teamId,
      ) || [];

    const highestSubmittedVersion =
      agentSubmissions.length > 0
        ? Math.max(
            ...agentSubmissions.map((submission) => submission.graph_version),
          )
        : 0;

    const hasUnpublishedChanges =
      isUserCreator && agent.graph_version > highestSubmittedVersion;

    if (!storeAgent) {
      return {
        hasUpdate: false,
        latestVersion: undefined,
        isUserCreator,
        hasPublishUpdate: agentSubmissions.length > 0 && hasUnpublishedChanges,
      };
    }

    const latestMarketplaceVersion =
      storeAgent.graph_versions.length > 0
        ? Math.max(...storeAgent.graph_versions.map((v) => parseInt(v, 10)))
        : undefined;

    const hasPublishUpdate =
      isUserCreator &&
      agent.graph_version >
        Math.max(latestMarketplaceVersion || 0, highestSubmittedVersion);

    // Whoever may not update one the team keeps isn't asked to.
    const hasMarketplaceUpdate =
      agent.can_update !== false &&
      latestMarketplaceVersion !== undefined &&
      latestMarketplaceVersion > agent.graph_version;

    return {
      hasUpdate: hasMarketplaceUpdate,
      latestVersion: latestMarketplaceVersion,
      isUserCreator,
      hasPublishUpdate,
    };
  }, [agent, storeAgentData, user, submissionsData, isSubmissionsLoading]);

  const handlePublishUpdate = () => {
    setModalOpen(true);
  };

  const handleUpdateToLatest = () => {
    if (!agent || marketplaceUpdateInfo.latestVersion === undefined) return;
    // Update to the specific marketplace version using the new graph_version parameter
    updateToLatestMutation.mutate({
      libraryAgentId: agent.id,
      data: {
        graph_version: marketplaceUpdateInfo.latestVersion,
      },
    });
  };

  return {
    hasAgentMarketplaceUpdate: marketplaceUpdateInfo.hasPublishUpdate,
    hasMarketplaceUpdate: marketplaceUpdateInfo.hasUpdate,
    latestMarketplaceVersion: marketplaceUpdateInfo.latestVersion,
    isUpdating: updateToLatestMutation.isPending,
    modalOpen,
    setModalOpen,
    handlePublishUpdate,
    handleUpdateToLatest,
  };
}

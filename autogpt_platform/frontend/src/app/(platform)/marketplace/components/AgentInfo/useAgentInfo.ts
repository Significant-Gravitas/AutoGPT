import {
  getGetV2ListLibraryAgentsQueryKey,
  usePostV2AddMarketplaceAgent,
} from "@/app/api/__generated__/endpoints/library/library";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useRouter } from "next/navigation";
import * as Sentry from "@sentry/nextjs";
import { useGetV2DownloadAgentFile } from "@/app/api/__generated__/endpoints/store/store";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { agentGraphExportFilename, exportAsJSONFile } from "@/lib/utils";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";
import { getLibraryAgentHref } from "@/services/org-team/builder";
import { useQueryClient } from "@tanstack/react-query";

interface UseAgentInfoProps {
  storeListingVersionId: string;
  libraryAgent?: LibraryAgent;
}

export const useAgentInfo = ({
  storeListingVersionId,
  libraryAgent,
}: UseAgentInfoProps) => {
  const { toast } = useToast();
  const router = useRouter();
  const queryClient = useQueryClient();
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const activeTeamID = useOrgTeamStore((state) => state.activeTeamID);
  const organizationsOn = useGetFlag(Flag.SHOW_ORG_SETTINGS);

  const {
    mutateAsync: addMarketplaceAgentToLibrary,
    isPending: isAddingAgentToLibrary,
  } = usePostV2AddMarketplaceAgent();

  const { refetch: downloadAgent, isFetching: isDownloadingAgent } =
    useGetV2DownloadAgentFile(storeListingVersionId, {
      query: {
        enabled: false,
        select: (data) => {
          return data.data;
        },
      },
    });

  function openLibraryAgent(agent: LibraryAgent) {
    router.push(
      getLibraryAgentHref(
        agent.id,
        agent.organization_id ?? activeOrgID ?? null,
        agent.team_id ?? activeTeamID ?? null,
      ),
    );
  }

  const handleOpenLibraryAgent = () => {
    if (!libraryAgent) return;
    openLibraryAgent(libraryAgent);
  };

  // Without organizations there is no workspace to pick: the workflow goes to
  // the personal one, and its Library page opens, as it always has.
  const handleAddToLibrary = async () => {
    try {
      const { data } = await addMarketplaceAgentToLibrary({
        data: { store_listing_version_id: storeListingVersionId },
      });
      await queryClient.invalidateQueries({
        queryKey: getGetV2ListLibraryAgentsQueryKey(),
      });
      openLibraryAgent(data as LibraryAgent);
      toast({
        title: "Workflow Added",
        description: "Redirecting to your library...",
        duration: 2000,
      });
    } catch (error) {
      Sentry.captureException(error);
      toast({
        title: "Error",
        description: "Failed to add workflow to library. Please try again.",
        variant: "destructive",
      });
    }
  };

  const handleDownload = async (agentName: string) => {
    try {
      const { data: file } = await downloadAgent();

      exportAsJSONFile(
        file as object,
        agentGraphExportFilename(file, agentName),
      );

      toast({
        title: "Download Complete",
        description: "Your workflow has been successfully downloaded.",
      });
    } catch (error) {
      Sentry.captureException(error);
      toast({
        title: "Error",
        description: "Failed to download workflow. Please try again.",
        variant: "destructive",
      });
    }
  };

  return {
    organizationsOn,
    isAddingAgentToLibrary,
    handleAddToLibrary,
    handleOpenLibraryAgent,
    handleDownload,
    isDownloadingAgent,
  };
};

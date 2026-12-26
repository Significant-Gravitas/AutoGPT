import {
  getGetV2GetAgentByStoreIdQueryKey,
  getGetV2ListLibraryAgentsQueryKey,
  usePostV2AddMarketplaceAgent,
} from "@/app/api/__generated__/endpoints/library/library";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useRouter } from "next/navigation";
import * as Sentry from "@sentry/nextjs";
import { useGetV2DownloadAgentFile } from "@/app/api/__generated__/endpoints/store/store";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { agentGraphExportFilename, exportAsJSONFile } from "@/lib/utils";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";
import { getLibraryAgentHref } from "@/services/org-team/builder";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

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
  // Which add button fits depends on the flag, so neither shows until it's
  // known.
  const { enabled: organizationsOn, ready: organizationsKnown } = useFlagStatus(
    Flag.SHOW_ORG_SETTINGS,
  );

  const { mutateAsync: addMarketplaceAgentToLibrary, isPending: isPosting } =
    usePostV2AddMarketplaceAgent();
  // Stays set after a successful add, so the button can't send a second one
  // while the page navigates away.
  const [hasAdded, setHasAdded] = useState(false);
  const isAddingAgentToLibrary = isPosting || hasAdded;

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
  // the personal workspace and its Library page opens.
  const handleAddToLibrary = async () => {
    let added: LibraryAgent;
    try {
      // The endpoint answers 201, and the mutator throws on any failure.
      ({ data: added } = (await addMarketplaceAgentToLibrary({
        data: { store_listing_version_id: storeListingVersionId },
      })) as { data: LibraryAgent });
    } catch (error) {
      Sentry.captureException(error);
      toast({
        title: "Error",
        description: "Failed to add workflow to library. Please try again.",
        variant: "destructive",
      });
      return;
    }
    // Keep the button busy until the page leaves, so it can't add twice, and
    // navigate at once: the cache refreshes don't need to finish first.
    setHasAdded(true);
    openLibraryAgent(added);
    toast({
      title: "Workflow Added",
      description: "Redirecting to your library...",
      duration: 2000,
    });
    void queryClient.invalidateQueries({
      queryKey: getGetV2ListLibraryAgentsQueryKey(),
    });
    // The listing page asks whether the workflow is in the Library by the
    // listing's version, so going back shows See runs, not Add again.
    const byStoreVersion = getGetV2GetAgentByStoreIdQueryKey("")[0];
    void queryClient.invalidateQueries({
      predicate: ({ queryKey }) =>
        typeof queryKey[0] === "string" &&
        queryKey[0].startsWith(byStoreVersion),
    });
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
    organizationsKnown,
    isAddingAgentToLibrary,
    handleAddToLibrary,
    handleOpenLibraryAgent,
    handleDownload,
    isDownloadingAgent,
  };
};

import { useAddTeamExpertWorkflow } from "@/app/api/__generated__/endpoints/experts/experts";
import { getGetV2ListLibraryAgentsQueryKey } from "@/app/api/__generated__/endpoints/library/library";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { fitsOnButton } from "@/components/layout/Navbar/components/OrganizationSwitcher/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import {
  listingOption,
  readListingVersion,
  type WorkflowInstallData,
} from "./helpers";
import { useWorkflowSearch } from "./useWorkflowSearch";

interface Args {
  expert: TeamExpert;
  teamName: string;
  isOpen: boolean;
  onClose: () => void;
}

export function useInstallTeamWorkflowPicker({
  expert,
  teamName,
  isOpen,
  onClose,
}: Args) {
  const queryClient = useQueryClient();
  const [pendingKey, setPendingKey] = useState<string | null>(null);
  const { mutateAsync: addWorkflow } = useAddTeamExpertWorkflow({
    request: getTenantRequestInit(expert.organization_id, null),
  });

  const search = useWorkflowSearch({
    isOpen,
    team: { orgID: expert.organization_id, teamID: expert.team_id },
    isOffered: (agent) => isTeamsOwn(agent) && !hasWorkflow(agent.id),
  });

  function hasWorkflow(libraryAgentID: string) {
    return expert.workflows.some(
      (workflow) => workflow.library_agent_id === libraryAgentID,
    );
  }

  async function install(
    key: string,
    readData: () => Promise<WorkflowInstallData>,
  ) {
    setPendingKey(key);
    try {
      const data = await readData();
      const isInstalled =
        "store_listing_version_id" in data &&
        expert.workflows.some(
          (workflow) =>
            workflow.store_listing_version_id === data.store_listing_version_id,
        );
      if (!isInstalled) {
        await addWorkflow({
          orgId: expert.organization_id,
          wsId: expert.team_id,
          expertId: expert.id,
          data,
        });
      }
      toast({
        title: isInstalled
          ? `Already installed on ${expert.name}`
          : `Installed on ${expert.name}`,
        variant: "success",
      });
      onClose();
    } catch (error: unknown) {
      toast({
        title: `Couldn't install on ${expert.name}`,
        description:
          error instanceof Error ? error.message : "Please try again.",
        variant: "destructive",
      });
    } finally {
      setPendingKey(null);
      // Also after a failure: the answer may have been lost, or somebody else
      // changed the expert. One from the Marketplace is the team's from now on.
      void invalidateTeamExpert(queryClient, expert);
      void queryClient.invalidateQueries({
        queryKey: getGetV2ListLibraryAgentsQueryKey(),
      });
    }
  }

  const options =
    search.source === "library"
      ? search.libraryResults.map((agent) => ({
          key: agent.id,
          name: agent.name,
          subtitle:
            agent.description?.trim() ||
            `From ${fitsOnButton(teamName) ? teamName : "the team"}'s workflows`,
          imageUrl: agent.image_url,
          onInstall: () =>
            void install(agent.id, async () => ({
              library_agent_id: agent.id,
            })),
        }))
      : search.marketplaceResults.map((agent) =>
          listingOption(agent, installFromListing),
        );

  function installFromListing(agent: StoreAgent) {
    return install(agent.agent_graph_id, async () => ({
      store_listing_version_id: await readListingVersion(agent),
    }));
  }

  return {
    search,
    options,
    /** The expert has one the team made itself. */
    hasTeamsOwn: expert.workflows.some(
      (workflow) =>
        workflow.library_agent_id && !workflow.store_listing_version_id,
    ),
    pendingKey,
  };
}

/** The team's to change. One it keeps from the Marketplace for another expert is
 *  installed from there, so that the expert knows where it comes from. */
function isTeamsOwn(agent: LibraryAgent) {
  return agent.owner_type === "TEAM" && agent.can_access_graph;
}

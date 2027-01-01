import { useAddTeamExpertWorkflow } from "@/app/api/__generated__/endpoints/experts/experts";
import { getGetV2ListLibraryAgentsQueryKey } from "@/app/api/__generated__/endpoints/library/library";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { okData } from "@/app/api/helpers";
import { readListingVersion, type WorkflowInstallData } from "./helpers";
import { sayInstalled } from "./sayInstalled";
import { useStillSameOpening } from "./useStillSameOpening";

interface Args {
  expert: TeamExpert;
  isOpen: boolean;
  onClose: () => void;
}

export function useInstallTeamWorkflowPicker({
  expert,
  isOpen,
  onClose,
}: Args) {
  const queryClient = useQueryClient();
  const [pendingKey, setPendingKey] = useState<string | null>(null);
  const startAsking = useStillSameOpening(isOpen);
  const { mutateAsync: addWorkflow } = useAddTeamExpertWorkflow({
    request: getTenantRequestInit(expert.organization_id, null),
  });

  async function install(
    key: string,
    readData: () => Promise<WorkflowInstallData>,
  ) {
    const isStillOpen = startAsking();
    setPendingKey(key);
    try {
      const added = okData(
        await addWorkflow({
          orgId: expert.organization_id,
          wsId: expert.team_id,
          expertId: expert.id,
          data: await readData(),
        }),
      );
      sayInstalled({
        expert,
        workflow: added?.expert.workflows.find(
          ({ id }) => id === added.workflow_id,
        ),
        alreadyThere: added?.already_there ?? null,
      });
      if (isStillOpen()) onClose();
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

  return {
    /** The one being installed. */
    pendingKey,
    installTeams: (agent: LibraryAgent) =>
      install(agent.id, async () => ({
        library_agent_id: agent.id,
      })),
    installFromListing: (agent: StoreAgent) =>
      install(agent.agent_graph_id, async () => ({
        store_listing_version_id: await readListingVersion(agent),
      })),
  };
}

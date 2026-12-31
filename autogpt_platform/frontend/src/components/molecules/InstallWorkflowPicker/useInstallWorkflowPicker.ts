import {
  getGetExpertQueryKey,
  getListExpertsQueryKey,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { useInstallExpertWorkflow } from "@/services/experts/scoped-mutations";
import { useListExperts } from "@/services/experts/scoped-queries";
import { Expert } from "@/app/api/__generated__/models/expert";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import {
  listingOption,
  readListingVersion,
  type WorkflowInstallData,
  workflowSubtitle,
} from "./helpers";
import { useWorkflowSearch } from "./useWorkflowSearch";

interface Args {
  mode: "pick-expert" | "pick-workflow";
  storeListingVersionId?: string;
  expertId?: string;
  open: boolean;
  onClose: () => void;
}

export function useInstallWorkflowPicker({
  mode,
  storeListingVersionId,
  expertId,
  open,
  onClose,
}: Args) {
  const queryClient = useQueryClient();
  const [pendingKey, setPendingKey] = useState<string | null>(null);

  const expertsQuery = useListExperts({
    query: { select: (x) => x.data as Expert[], enabled: open },
  });
  const hiredExperts = (expertsQuery.data ?? []).filter(
    (expert) => !expert.is_template && !expert.is_archived,
  );
  const targetExpert = hiredExperts.find((expert) => expert.id === expertId);

  const search = useWorkflowSearch({
    isOpen: open && mode === "pick-workflow",
    isWaiting: expertsQuery.isPending,
    isOffered: (agent) =>
      !targetExpert?.workflows.some(
        (workflow) => workflow.library_agent_id === agent.id,
      ),
  });

  const { mutateAsync: installWorkflow } = useInstallExpertWorkflow();

  async function installOnExpert(expert: Expert) {
    if (!storeListingVersionId) return;
    setPendingKey(expert.id);
    try {
      await install(expert, {
        store_listing_version_id: storeListingVersionId,
      });
    } finally {
      setPendingKey(null);
    }
  }

  async function installLibraryAgent(agent: LibraryAgent) {
    if (!targetExpert) return;
    setPendingKey(agent.id);
    try {
      await install(targetExpert, { library_agent_id: agent.id });
    } finally {
      setPendingKey(null);
    }
  }

  async function installFromListing(agent: StoreAgent) {
    if (!targetExpert) return;
    setPendingKey(agent.agent_graph_id);
    try {
      await install(targetExpert, {
        store_listing_version_id: await readListingVersion(agent),
      });
    } catch {
      toast({
        title: `Couldn't install on ${targetExpert.name}`,
        description: "Something went wrong. Please try again.",
        variant: "destructive",
      });
    } finally {
      setPendingKey(null);
    }
  }

  async function install(expert: Expert, data: WorkflowInstallData) {
    if (isAlreadyInstalled(expert, data)) {
      toast({
        title: `Already installed on ${expert.name}`,
        variant: "success",
      });
      onClose();
      return;
    }
    try {
      await installWorkflow({ expertId: expert.id, data });
      // Both: the picker is opened from the team list and from one expert's
      // own page, whose workflow section reads the single-expert query.
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: getListExpertsQueryKey() }),
        queryClient.invalidateQueries({
          queryKey: getGetExpertQueryKey(expert.id),
        }),
      ]);
      toast({ title: `Installed on ${expert.name}`, variant: "success" });
      onClose();
    } catch {
      toast({
        title: `Couldn't install on ${expert.name}`,
        description: "Something went wrong. Please try again.",
        variant: "destructive",
      });
    }
  }

  const title =
    mode === "pick-expert"
      ? "Install on an expert"
      : `Install a workflow${targetExpert ? ` on ${targetExpert.name}` : ""}`;

  const options =
    search.source === "library"
      ? search.libraryResults.map((agent) => ({
          key: agent.id,
          name: agent.name,
          subtitle: workflowSubtitle(agent.description),
          imageUrl: agent.image_url,
          onInstall: () => void installLibraryAgent(agent),
        }))
      : search.marketplaceResults.map((agent) =>
          listingOption(agent, installFromListing),
        );

  return { title, hiredExperts, search, options, pendingKey, installOnExpert };
}

function isAlreadyInstalled(expert: Expert, data: WorkflowInstallData) {
  return expert.workflows.some((workflow) =>
    "library_agent_id" in data
      ? workflow.library_agent_id === data.library_agent_id
      : workflow.store_listing_version_id === data.store_listing_version_id,
  );
}

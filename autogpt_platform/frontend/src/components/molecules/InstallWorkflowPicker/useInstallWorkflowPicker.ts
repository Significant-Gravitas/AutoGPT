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
import { okData } from "@/app/api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { readListingVersion, type WorkflowInstallData } from "./helpers";
import { sayInstalled } from "./sayInstalled";
import { useStillSameOpening } from "./useStillSameOpening";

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

  const startAsking = useStillSameOpening(open);

  const expertsQuery = useListExperts({
    query: { select: (x) => x.data as Expert[], enabled: open },
  });
  const hiredExperts = (expertsQuery.data ?? []).filter(
    (expert) => !expert.is_template && !expert.is_archived,
  );
  const targetExpert = hiredExperts.find((expert) => expert.id === expertId);

  const { mutateAsync: installWorkflow } = useInstallExpertWorkflow();

  async function installOnExpert(expert: Expert) {
    if (!storeListingVersionId) return;
    const isStillOpen = startAsking();
    setPendingKey(expert.id);
    try {
      await install(
        expert,
        { store_listing_version_id: storeListingVersionId },
        isStillOpen,
      );
    } finally {
      setPendingKey(null);
    }
  }

  async function installLibraryAgent(agent: LibraryAgent) {
    if (!targetExpert) return;
    const isStillOpen = startAsking();
    setPendingKey(agent.id);
    try {
      await install(targetExpert, { library_agent_id: agent.id }, isStillOpen);
    } finally {
      setPendingKey(null);
    }
  }

  async function installFromListing(agent: StoreAgent) {
    if (!targetExpert) return;
    const isStillOpen = startAsking();
    setPendingKey(agent.agent_graph_id);
    try {
      await install(
        targetExpert,
        { store_listing_version_id: await readListingVersion(agent) },
        isStillOpen,
      );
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

  async function install(
    expert: Expert,
    data: WorkflowInstallData,
    isStillOpen: () => boolean,
  ) {
    try {
      const installed = okData(
        await installWorkflow({ expertId: expert.id, data }),
      );
      // Both: the picker is opened from the team list and from one expert's
      // own page, whose workflow section reads the single-expert query.
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: getListExpertsQueryKey() }),
        queryClient.invalidateQueries({
          queryKey: getGetExpertQueryKey(expert.id),
        }),
      ]);
      sayInstalled({
        expert,
        workflow: installed,
        alreadyThere: installed?.already_there ?? null,
      });
      if (isStillOpen()) onClose();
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

  return {
    title,
    hiredExperts,
    targetExpert,
    isLoadingExperts: expertsQuery.isPending,
    pendingKey,
    installOnExpert,
    installLibraryAgent,
    installFromListing,
  };
}

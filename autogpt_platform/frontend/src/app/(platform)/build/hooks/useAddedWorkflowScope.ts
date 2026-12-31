import { parseAsString, useQueryState } from "nuqs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useNewWorkScope } from "@/components/contextual/TeamPicker/useNewWorkScope";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useGraphStore } from "../stores/graphStore";
import { useBuilderTenantScope } from "./useBuilderTenantScope";

// Where a marketplace workflow goes that is added from the builder's block
// menu: with the saved workflow it is added to, whose people have to be able
// to run it, or where a first save would put a new one.
export function useAddedWorkflowScope() {
  const { toast } = useToast();
  const tenantScope = useBuilderTenantScope();
  const { organizationId } = tenantScope;
  const [flowID] = useQueryState("flowID", parseAsString);
  const loadedGraph = useGraphStore((state) => state.loadedGraph);
  const newWork = useNewWorkScope(organizationId);
  const { offReason } = useOrgWork(organizationId);

  const openGraph = loadedGraph?.id === flowID ? loadedGraph : null;
  // Once it has loaded, its own place counts, which can be no team at all.
  const { teamId, isReady } = flowID
    ? {
        teamId: openGraph?.team_id ?? null,
        isReady: tenantScope.isReady && openGraph !== null,
      }
    : newWork;

  // Says why nothing can be added yet, and asks again for teams that couldn't
  // be loaded.
  function canAdd() {
    if (offReason) return false;
    if (isReady) return true;
    const isMissingTeams = !flowID && newWork.teamsFailed;
    if (isMissingTeams) newWork.retryTeams();
    toast({
      title: "Failed to add workflow to library",
      description: isMissingTeams
        ? "We couldn't load your teams."
        : "Your workflow is still loading. Try again in a moment.",
      variant: "destructive",
    });
    return false;
  }

  return {
    canAdd,
    offReason,
    addRequest: getTenantRequestInit(organizationId, teamId, isReady),
  };
}

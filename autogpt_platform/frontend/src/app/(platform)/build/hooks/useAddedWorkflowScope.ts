import { parseAsString, useQueryState } from "nuqs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { useToast } from "@/components/molecules/Toast/use-toast";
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
  const teamSelection = useCreateTeamSelection(organizationId);

  const openGraph = loadedGraph?.id === flowID ? loadedGraph : null;
  const savedScope = {
    teamId: openGraph?.team_id ?? tenantScope.teamId,
    isReady: tenantScope.isReady && (!flowID || openGraph !== null),
  };
  const { teamId, isReady } =
    flowID || organizationId === null ? savedScope : teamSelection;

  // Says why nothing can be added yet, and asks again for teams that couldn't
  // be loaded.
  function canAdd() {
    if (isReady) return true;
    const isMissingTeams = !flowID && teamSelection.teamsFailed;
    if (isMissingTeams) teamSelection.retryTeams();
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
    addRequest: getTenantRequestInit(organizationId, teamId, isReady),
  };
}

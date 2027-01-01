import { getV2GetSpecificAgent } from "@/app/api/__generated__/endpoints/store/store";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import { fitsOnButton } from "@/components/layout/Navbar/components/OrganizationSwitcher/helpers";
import type { WorkflowOption } from "./components/PickWorkflow";

export type InstallWorkflowSource = "library" | "marketplace";

export const INSTALL_WORKFLOW_SOURCES: {
  id: InstallWorkflowSource;
  label: string;
}[] = [
  { id: "library", label: "Your workflows" },
  { id: "marketplace", label: "Marketplace" },
];

export const SEARCH_MARKETPLACE = "Search the Marketplace";

/** A team's name where there is little room for it. */
export function nameOnLabel(teamName: string) {
  return fitsOnButton(teamName) ? teamName : "the team";
}

/** Whether an expert has a workflow, an earlier one of its versions included: the
 *  server would add another beside it. */
export function isOn(workflows: ExpertWorkflowRef[], graphID: string) {
  return workflows.some((workflow) => workflow.graph_id === graphID);
}

export type WorkflowInstallData =
  | { library_agent_id: string }
  | { store_listing_version_id: string };

/** Row subtitle: the workflow's own description, or a neutral source label.
 *  A user's own agent has no marketplace creator, so `creator_name` reads
 *  "Unknown" there. */
export function workflowSubtitle(description: string | null | undefined) {
  return description?.trim() || "From your library";
}

/** A workflow of the Marketplace, as a row. */
export function listingOption(
  agent: StoreAgent,
  install: (agent: StoreAgent) => Promise<void>,
): WorkflowOption {
  return {
    key: agent.agent_graph_id,
    name: agent.agent_name,
    subtitle: `by ${agent.creator}`,
    imageUrl: agent.agent_image,
    onInstall: () => void install(agent),
  };
}

/** What an install names, which the list of the Marketplace doesn't carry. */
export async function readListingVersion(agent: StoreAgent) {
  const details = await getV2GetSpecificAgent(
    agent.creator.toLowerCase(),
    agent.slug,
  );
  if (details.status !== 200) {
    throw new Error("This workflow could not be read from the Marketplace.");
  }
  return details.data.store_listing_version_id;
}

import type { Expert } from "@/app/api/__generated__/models/expert";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";

import {
  INSTALL_WORKFLOW_SOURCES,
  listingOption,
  SEARCH_MARKETPLACE,
  workflowSubtitle,
} from "../helpers";
import { useWorkflowSearch } from "../useWorkflowSearch";
import { PickWorkflow } from "./PickWorkflow";

interface Props {
  /** Undefined until it is known. */
  expert: Expert | undefined;
  isLoadingExpert: boolean;
  pendingKey: string | null;
  onInstallOwn: (agent: LibraryAgent) => Promise<void>;
  onInstallListing: (agent: StoreAgent) => Promise<void>;
}

/** What a person's own expert can get. Of its own, so that it is gone with the
 *  dialog, and each opening starts anew. */
export function PickOwnWorkflow({
  expert,
  isLoadingExpert,
  pendingKey,
  onInstallOwn,
  onInstallListing,
}: Props) {
  const search = useWorkflowSearch({
    isWaiting: isLoadingExpert,
    isOffered: (agent) =>
      !expert?.workflows.some(
        (workflow) => workflow.library_agent_id === agent.id,
      ),
  });
  const isLibrary = search.source === "library";

  return (
    <PickWorkflow
      search={search}
      sources={INSTALL_WORKFLOW_SOURCES}
      placeholder={isLibrary ? "Search your workflows" : SEARCH_MARKETPLACE}
      options={
        isLibrary
          ? search.libraryResults.map((agent) => ({
              key: agent.id,
              name: agent.name,
              subtitle: workflowSubtitle(agent.description),
              imageUrl: agent.image_url,
              onInstall: () => void onInstallOwn(agent),
            }))
          : search.marketplaceResults.map((agent) =>
              listingOption(agent, onInstallListing),
            )
      }
      emptyLine={
        isLibrary ? "No workflows in your library." : "No workflows found."
      }
      pendingKey={pendingKey}
    />
  );
}

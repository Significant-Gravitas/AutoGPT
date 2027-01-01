import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import {
  nameFirstInSentence,
  nameInSentence,
} from "@/components/molecules/TeamRow/helpers";

import {
  isOn,
  listingOption,
  nameOnLabel,
  SEARCH_MARKETPLACE,
} from "../helpers";
import { useWorkflowSearch } from "../useWorkflowSearch";
import { PickWorkflow } from "./PickWorkflow";

interface Props {
  expert: TeamExpert;
  teamName: string;
  pendingKey: string | null;
  onInstallTeams: (agent: LibraryAgent) => Promise<void>;
  onInstallListing: (agent: StoreAgent) => Promise<void>;
}

/** What a team's expert can get. Of its own, so that it is gone with the
 *  dialog, and each opening starts anew. */
export function PickTeamWorkflow({
  expert,
  teamName,
  pendingKey,
  onInstallTeams,
  onInstallListing,
}: Props) {
  const search = useWorkflowSearch({
    team: { orgID: expert.organization_id, teamID: expert.team_id },
    isOffered: (agent) =>
      isTeamsOwn(agent) && !isOn(expert.workflows, agent.graph_id),
  });
  const team = nameInSentence(teamName);
  const label = nameOnLabel(teamName);
  const isTeams = search.source === "library";
  // One the team made itself.
  const hasTeamsOwn = expert.workflows.some(
    (workflow) =>
      workflow.library_agent_id && !workflow.store_listing_version_id,
  );
  const emptyLine =
    !isTeams || search.isNarrowed
      ? "No workflows found."
      : hasTeamsOwn
        ? `${expert.name} has all of ${team}'s own workflows already.`
        : `${nameFirstInSentence(teamName)} has no workflows of its own yet.`;

  return (
    <PickWorkflow
      search={search}
      sources={[
        {
          id: "library",
          label: `${label === teamName ? label : "The team"}'s workflows`,
        },
        { id: "marketplace", label: "Marketplace" },
      ]}
      placeholder={isTeams ? `Search ${team}'s workflows` : SEARCH_MARKETPLACE}
      options={
        isTeams
          ? search.libraryResults.map((agent) => ({
              key: agent.id,
              name: agent.name,
              subtitle:
                agent.description?.trim() || `From ${label}'s workflows`,
              imageUrl: agent.image_url,
              onInstall: () => void onInstallTeams(agent),
            }))
          : search.marketplaceResults.map((agent) =>
              listingOption(agent, onInstallListing),
            )
      }
      emptyLine={emptyLine}
      note={
        isTeams
          ? `Your own workflows can't be added. They would leave ${team} with you.`
          : undefined
      }
      pendingKey={pendingKey}
    />
  );
}

/** The team's to change. One it keeps from the Marketplace for another expert is
 *  installed from there, so that the expert knows where it comes from. */
function isTeamsOwn(agent: LibraryAgent) {
  return agent.owner_type === "TEAM" && agent.can_access_graph;
}

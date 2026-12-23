import { useGetExpert } from "@/services/experts/scoped-queries";
import { useCopilotTenantScope } from "../../CopilotTenantScopeContext";
import type { ChatDestination } from "./components/TeamChip/useChatPlaces";

interface Args {
  /** The expert the new chat is with; null for Otto. */
  expertID: string | null;
  isLoadingRecipient: boolean;
  createTeamID: string | null;
  isTeamContextReady: boolean;
}

// The one answer to where a new chat goes. A chat with Otto goes to the team
// picked on the page. A chat with an expert goes to the organization and team
// saved on the expert, whatever the page has picked: the server decides that.
export function useChatDestination({
  expertID,
  isLoadingRecipient,
  createTeamID,
  isTeamContextReady,
}: Args): ChatDestination {
  const { organizationId } = useCopilotTenantScope();
  const { data: expert } = useGetExpert(expertID ?? "", {
    query: {
      enabled: expertID !== null,
      select: (response) => (response.status === 200 ? response.data : null),
      staleTime: 60_000,
    },
  });

  if (expertID !== null && expert) {
    return {
      organizationID: expert.organization_id ?? null,
      teamID: expert.team_id ?? null,
    };
  }
  const isKnown =
    expertID === null && !isLoadingRecipient && isTeamContextReady;
  return {
    organizationID: organizationId,
    teamID: isKnown ? createTeamID : undefined,
  };
}

import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { neededProviders } from "@/components/contextual/ExpertConnections/helpers";
import { serviceLabelFromIcon } from "@/components/contextual/IntegrationsPanel/helpers";
import {
  gapsIn,
  namesOf,
} from "@/components/contextual/SharedConnections/google-parts";
import { useTeamConnections } from "@/components/contextual/SharedConnections/useTeamConnections";

/** The connections the expert may use, and what each of its workflows can't
 *  use yet. Shares its answers with the Connections tab. */
export function useWorksWith(expert: TeamExpert) {
  const { ofTeam, ofOrg, usersOf, ...connections } = useTeamConnections({
    orgID: expert.organization_id,
    teamID: expert.team_id,
    experts: [expert],
  });
  const isError = connections.isError || connections.areUsersUnknown;
  const isLoading = connections.isLoading || connections.areUsersLoading;
  const used =
    isError || isLoading
      ? null
      : [...ofTeam, ...ofOrg].filter(
          (connection) => (usersOf(connection)?.length ?? 0) > 0,
        );

  return {
    /** Null while they aren't known. */
    used,
    isError,
    retry: connections.refetch,
    /** The names of what it waits for: services, and the parts of Google that no
     *  connection the expert uses allows. */
    needsOf: (workflow: ExpertWorkflowRef) => [
      ...namesOf(gapsIn([workflow], used ?? []).flatMap(({ parts }) => parts)),
      ...neededProviders({
        workflows: [workflow],
        // The expert itself is read apart from them, and can be a moment behind.
        connected_providers:
          used?.map(({ provider }) => provider) ?? expert.connected_providers,
      }).map(serviceLabelFromIcon),
    ],
  };
}

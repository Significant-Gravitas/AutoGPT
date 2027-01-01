import { useState } from "react";

import { useListTeamExpertRoutines } from "@/app/api/__generated__/endpoints/experts/experts";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { okData } from "@/app/api/helpers";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

interface Lost {
  connectionID: string;
  service: string;
  /** Null when the routines hadn't been read. */
  titles: string[] | null;
}

interface Args {
  expert: TeamExpert;
  /** Only whoever chooses what the expert uses can take anything away. */
  canChoose: boolean;
}

/** The server takes a connection that is turned off out of the expert's
 *  routines too, and turning it on again doesn't put it back. Keeps which
 *  routines that were, for as long as the list is open. */
export function useRoutineConnections({ expert, canChoose }: Args) {
  const { data: routines } = useListTeamExpertRoutines(
    expert.organization_id,
    expert.team_id,
    expert.id,
    {
      query: {
        enabled: canChoose,
        select: (response) => okData(response)?.routines,
      },
      request: getTenantRequestInit(expert.organization_id, null),
    },
  );
  const [lost, setLost] = useState<Lost[]>([]);

  /** The titles of the routines that may use it. */
  function routinesOf(connection: SharedCredentialMeta) {
    return (routines ?? [])
      .filter(({ connection_ids: ids }) => ids?.includes(connection.id))
      .map(({ title }) => title);
  }

  /** Asked before a connection is turned off; what it gives back is called
   *  once it is. */
  function beforeTakingAway(connection: SharedCredentialMeta) {
    const titles = routines ? routinesOf(connection) : null;
    return function noteLost() {
      if (titles?.length === 0) return;
      setLost((before) => [
        ...before.filter(({ connectionID }) => connectionID !== connection.id),
        {
          connectionID: connection.id,
          service: serviceName(connection),
          titles,
        },
      ]);
    };
  }

  return {
    /** Also while they aren't known. */
    mayHaveRoutines: routines?.length !== 0,
    routinesOf,
    lost,
    beforeTakingAway,
  };
}

import { parseAsString, useQueryState } from "nuqs";

import { useListTeamExpertConnections } from "@/app/api/__generated__/endpoints/experts/experts";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertConnection } from "@/app/api/__generated__/models/teamExpertConnection";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { whoManages } from "@/services/experts/team-managers";

import { useReader } from "../../useReader";
import { useTeamRoutines } from "../../useTeamRoutines";
import { describeRoutine, type RoutineWords } from "./helpers";

export interface ShownRoutine {
  routine: TeamExpertRoutine;
  words: RoutineWords;
  /** The connections its runs may use. Null while that isn't known. */
  uses: TeamExpertConnection[] | null;
  /** The reader is responsible for it. */
  isReaders: boolean;
}

interface Args {
  expert: TeamExpert;
  teamName: string;
  orgName: string;
  canManage: boolean;
}

export function useRoutinesTab({ expert, teamName, orgName, canManage }: Args) {
  const orgID = expert.organization_id;
  const { routines, isError, retry } = useTeamRoutines(expert);
  const [openID, setOpenID] = useQueryState(
    "routine",
    parseAsString.withOptions({ history: "push" }),
  );
  const { timeZone, zone, nameOf } = useReader(orgID);
  const isEmpty = routines?.length === 0;
  const { data: teamMembers } = useGetV2ListWorkspaceMembers(
    orgID,
    expert.team_id,
    { query: { enabled: isEmpty && !canManage, select: okData } },
  );
  const connections = useListTeamExpertConnections(
    orgID,
    expert.team_id,
    expert.id,
    {
      query: { select: (response) => okData(response)?.connections },
      request: getTenantRequestInit(orgID, null),
    },
  );

  function whatItUses({ connection_ids: ids }: TeamExpertRoutine) {
    if (!ids?.length) return [];
    return (
      connections.data?.filter(({ id }) => id !== null && ids.includes(id)) ??
      null
    );
  }

  function show(routine: TeamExpertRoutine): ShownRoutine {
    const who = nameOf(routine.responsible_user_id);
    return {
      routine,
      isReaders: who === "you",
      words: describeRoutine({
        routine,
        who,
        teamName,
        orgName,
        readerTimezone: timeZone,
      }),
      uses: whatItUses(routine),
    };
  }

  function find(id: string | null) {
    const routine = routines?.find((one) => one.id === id);
    return routine ? show(routine) : null;
  }

  return {
    routines: routines?.map(show) ?? null,
    timeZone,
    zone,
    isError,
    retry,
    /** Asks again for the connections, once they couldn't be read. */
    retryConnections: connections.isError
      ? () => void connections.refetch()
      : undefined,
    managers: teamMembers ? whoManages({ name: teamName }, teamMembers) : null,
    connections: connections.data ?? null,
    isConnectionsError: connections.isError,
    openID,
    open: find(openID),
    find,
    show,
    openRoutine: (id: string) => void setOpenID(id),
    /** Only that one, if another has been opened since. */
    closeRoutine: (id: string) =>
      void setOpenID((open) => (open === id ? null : open)),
  };
}

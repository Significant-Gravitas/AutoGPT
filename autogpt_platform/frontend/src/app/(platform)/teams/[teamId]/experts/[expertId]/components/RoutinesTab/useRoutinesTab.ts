import { parseAsString, useQueryState } from "nuqs";

import { useListTeamExpertConnections } from "@/app/api/__generated__/endpoints/experts/experts";
import {
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaceMembers,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertConnection } from "@/app/api/__generated__/models/teamExpertConnection";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useUserTimezone } from "@/lib/hooks/useUserTimezone";
import { getViewerTimezone } from "@/lib/timezone-utils";
import { whoManages } from "@/services/experts/team-managers";

import { useTeamRoutines } from "../../useTeamRoutines";
import { describeRoutine, type RoutineWords } from "./helpers";

export interface ShownRoutine {
  routine: TeamExpertRoutine;
  words: RoutineWords;
  /** The connections its runs may use. Null while that isn't known. */
  uses: TeamExpertConnection[] | null;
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
  const { user } = useAuth();
  const { data: orgMembers } = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData },
  });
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
  const readerTimezone = getViewerTimezone(useUserTimezone());

  function whoIsResponsible({ responsible_user_id: id }: TeamExpertRoutine) {
    if (id === null) return null;
    if (id === user?.id) return "you" as const;
    const member = orgMembers?.find(({ user_id }) => user_id === id);
    const name = member?.name?.trim() || member?.email;
    return name ? { name } : null;
  }

  function whatItUses({ connection_ids: ids }: TeamExpertRoutine) {
    if (!ids?.length) return [];
    return (
      connections.data?.filter(({ id }) => id !== null && ids.includes(id)) ??
      null
    );
  }

  function show(routine: TeamExpertRoutine): ShownRoutine {
    return {
      routine,
      words: describeRoutine({
        routine,
        who: whoIsResponsible(routine),
        teamName,
        orgName,
        readerTimezone,
      }),
      uses: whatItUses(routine),
    };
  }

  const open = routines?.find(({ id }) => id === openID);
  return {
    routines: routines?.map(show) ?? null,
    isError,
    retry,
    /** Asks again for the connections, once they couldn't be read. */
    retryConnections: connections.isError
      ? () => void connections.refetch()
      : undefined,
    managers: teamMembers ? whoManages({ name: teamName }, teamMembers) : null,
    open: open ? show(open) : null,
    openRoutine: (id: string) => void setOpenID(id),
    closeRoutine: () => void setOpenID(null),
  };
}

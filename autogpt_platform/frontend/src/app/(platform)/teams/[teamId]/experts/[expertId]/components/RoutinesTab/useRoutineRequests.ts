import {
  addTeamExpertRoutine,
  disableTeamExpertRoutine,
  enableTeamExpertRoutine,
  getListTeamExpertConnectionsQueryKey,
  getListTeamExpertRoutinesQueryKey,
  getListTeamExpertRoutinesQueryOptions,
  removeTeamExpertRoutine,
  updateTeamExpertRoutine,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { getGetHomeDashboardQueryKey } from "@/app/api/__generated__/endpoints/home/home";
import type { AddTeamExpertRoutineRequest } from "@/app/api/__generated__/models/addTeamExpertRoutineRequest";
import type { ChangeTeamExpertRoutineRequest } from "@/app/api/__generated__/models/changeTeamExpertRoutineRequest";
import type { SwitchTeamExpertRoutineOnRequest } from "@/app/api/__generated__/models/switchTeamExpertRoutineOnRequest";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

/** What somebody who manages the expert does with its routines. Each answers
 *  null when it was refused, and says why. */
export function useRoutineRequests(expert: TeamExpert) {
  const queryClient = useQueryClient();
  // One may be closed while it runs, and the next begun.
  const [running, setRunning] = useState(0);
  const place = [expert.organization_id, expert.team_id, expert.id] as const;
  const request = getTenantRequestInit(expert.organization_id, null);

  async function ask<Answer>(
    send: () => Promise<Answer>,
    onRefused?: (error: unknown) => boolean,
  ) {
    setRunning((count) => count + 1);
    try {
      return await send();
    } catch (error) {
      if (!onRefused?.(error)) {
        toast({
          title: "That didn't work",
          description: error instanceof Error ? error.message : "Try again.",
          variant: "destructive",
        });
      }
      return null;
    } finally {
      // Also after a refusal: somebody else may have changed it.
      await queryClient.invalidateQueries({
        queryKey: getListTeamExpertRoutinesQueryKey(...place),
      });
      void queryClient.invalidateQueries({
        queryKey: getListTeamExpertConnectionsQueryKey(...place),
      });
      void queryClient.invalidateQueries({
        queryKey: getGetHomeDashboardQueryKey(),
      });
      setRunning((count) => count - 1);
    }
  }

  return {
    isPending: running > 0,
    /** The routine as it is now, read anew. Null when that failed, which it says,
     *  or when somebody has removed it. */
    readNow: async (id: string) => {
      const list = await ask(async () =>
        okData(
          await queryClient.fetchQuery({
            ...getListTeamExpertRoutinesQueryOptions(...place, { request }),
            staleTime: 0,
          }),
        ),
      );
      return list?.routines.find((routine) => routine.id === id) ?? null;
    },
    /** `onConflict`: it isn't the routine they agreed to any more, or it still
     *  asks something. It says whether anybody was told. */
    switchOn: (
      { id }: TeamExpertRoutine,
      wanted: SwitchTeamExpertRoutineOnRequest,
      onConflict: (reason: string) => boolean,
    ) =>
      ask(
        async () =>
          okData(await enableTeamExpertRoutine(...place, id, wanted, request)),
        (error) => {
          if (!(error instanceof ApiError) || error.status !== 409)
            return false;
          return onConflict(error.message);
        },
      ),
    switchOff: async ({ id, title }: TeamExpertRoutine) => {
      const off = await ask(() =>
        disableTeamExpertRoutine(...place, id, request),
      );
      if (off) toast({ title: `“${title}” is off` });
      return off !== null;
    },
    add: (wanted: AddTeamExpertRoutineRequest) =>
      ask(async () =>
        okData(await addTeamExpertRoutine(...place, wanted, request)),
      ),
    change: (
      { id }: TeamExpertRoutine,
      wanted: ChangeTeamExpertRoutineRequest,
    ) =>
      ask(async () =>
        okData(await updateTeamExpertRoutine(...place, id, wanted, request)),
      ),
    remove: async ({ id, title }: TeamExpertRoutine) => {
      const removed = await ask(() =>
        removeTeamExpertRoutine(...place, id, request),
      );
      if (removed) toast({ title: `“${title}” was removed` });
      return removed !== null;
    },
  };
}

export type RoutineRequests = ReturnType<typeof useRoutineRequests>;

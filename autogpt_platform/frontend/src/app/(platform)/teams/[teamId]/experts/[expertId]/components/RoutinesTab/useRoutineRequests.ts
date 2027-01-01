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

/** What a request is about that adds one. */
export const NEW_ROUTINE = "new";

/** What somebody who manages the expert does with its routines. Each answers
 *  null when it was refused, and says why. */
export function useRoutineRequests(expert: TeamExpert) {
  const queryClient = useQueryClient();
  // For which routines one runs, once for each. A dialog may be closed meanwhile,
  // and the next one begun.
  const [running, setRunning] = useState<string[]>([]);
  const place = [expert.organization_id, expert.team_id, expert.id] as const;
  const request = getTenantRequestInit(expert.organization_id, null);

  async function ask<Answer>(
    about: string,
    send: () => Promise<Answer>,
    onRefused?: (error: unknown) => boolean,
  ) {
    setRunning((before) => [...before, about]);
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
      setRunning((before) => before.toSpliced(before.indexOf(about), 1));
    }
  }

  return {
    /** Of that routine, or `NEW_ROUTINE`. */
    isPending: (about: string) => running.includes(about),
    /** The routine as it is now, read anew. Null when that failed, which it says,
     *  or when somebody has removed it. */
    readNow: async (id: string) => {
      const list = await ask(id, async () =>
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
        id,
        async () =>
          okData(await enableTeamExpertRoutine(...place, id, wanted, request)),
        (error) => {
          if (!(error instanceof ApiError) || error.status !== 409)
            return false;
          return onConflict(error.message);
        },
      ),
    switchOff: async ({ id, title }: TeamExpertRoutine) => {
      const off = await ask(id, () =>
        disableTeamExpertRoutine(...place, id, request),
      );
      if (off) toast({ title: `“${title}” is off` });
      return off !== null;
    },
    add: (wanted: AddTeamExpertRoutineRequest) =>
      ask(NEW_ROUTINE, async () =>
        okData(await addTeamExpertRoutine(...place, wanted, request)),
      ),
    change: (
      { id }: TeamExpertRoutine,
      wanted: ChangeTeamExpertRoutineRequest,
    ) =>
      ask(id, async () =>
        okData(await updateTeamExpertRoutine(...place, id, wanted, request)),
      ),
    /** Only as long as it is the routine that was shown. */
    remove: async ({ id, title, version }: TeamExpertRoutine) => {
      const removed = await ask(id, () =>
        removeTeamExpertRoutine(...place, id, { version }, request),
      );
      if (removed) toast({ title: `“${title}” was removed` });
      return removed !== null;
    },
  };
}

export type RoutineRequests = ReturnType<typeof useRoutineRequests>;

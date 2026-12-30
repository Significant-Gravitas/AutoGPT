import {
  addTeamExpertRoutine,
  disableTeamExpertRoutine,
  enableTeamExpertRoutine,
  getListTeamExpertRoutinesQueryKey,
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
  const [isPending, setIsPending] = useState(false);
  const place = [expert.organization_id, expert.team_id, expert.id] as const;
  const request = getTenantRequestInit(expert.organization_id, null);

  async function ask<Answer>(
    send: () => Promise<Answer>,
    onRefused?: (error: unknown) => boolean,
  ) {
    setIsPending(true);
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
        queryKey: getGetHomeDashboardQueryKey(),
      });
      setIsPending(false);
    }
  }

  return {
    isPending,
    /** `onConflict`: it isn't the routine they agreed to any more, or it still
     *  asks something. */
    switchOn: (
      { id }: TeamExpertRoutine,
      wanted: SwitchTeamExpertRoutineOnRequest,
      onConflict: (reason: string) => void,
    ) =>
      ask(
        async () =>
          okData(await enableTeamExpertRoutine(...place, id, wanted, request)),
        (error) => {
          if (!(error instanceof ApiError) || error.status !== 409)
            return false;
          onConflict(error.message);
          return true;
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

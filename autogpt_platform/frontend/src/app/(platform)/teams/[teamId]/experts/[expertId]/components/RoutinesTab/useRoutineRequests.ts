import {
  addTeamExpertRoutine,
  disableTeamExpertRoutine,
  enableTeamExpertRoutine,
  getListTeamExpertConnectionsQueryKey,
  getListTeamExpertRoutinesQueryKey,
  type listTeamExpertRoutinesResponse,
  removeTeamExpertRoutine,
  updateTeamExpertRoutine,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { getGetHomeDashboardQueryKey } from "@/app/api/__generated__/endpoints/home/home";
import type { AddTeamExpertRoutineRequest } from "@/app/api/__generated__/models/addTeamExpertRoutineRequest";
import type { ChangeTeamExpertRoutineRequest } from "@/app/api/__generated__/models/changeTeamExpertRoutineRequest";
import type { SwitchTeamExpertRoutineOnRequest } from "@/app/api/__generated__/models/switchTeamExpertRoutineOnRequest";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import type { TeamExpertRoutineRefusal } from "@/app/api/__generated__/models/teamExpertRoutineRefusal";
import { okData } from "@/app/api/helpers";
import { transformDates } from "@/app/api/mutators/date-transformer";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/api-error";
import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";

/** What a request is about that adds one. */
export const NEW_ROUTINE = "new";

/** It isn't the routine any more that was shown, and nothing was done. */
export interface ChangedMeanwhile {
  /** As it is now. Null once it has been removed. */
  now: TeamExpertRoutine | null;
}

/** What somebody who manages the expert does with its routines. Each answers
 *  null when it was refused, and says why. */
export function useRoutineRequests(expert: TeamExpert) {
  const queryClient = useQueryClient();
  // For which routines one runs, once for each. A dialog may be closed meanwhile,
  // and the next one begun.
  const [running, setRunning] = useState<string[]>([]);
  // The removed ones that nobody has to be told of any more.
  const known = useRef(new Set<string>());
  const place = [expert.organization_id, expert.team_id, expert.id] as const;
  const listKey = getListTeamExpertRoutinesQueryKey(...place);
  const request = getTenantRequestInit(expert.organization_id, null);

  /** The list has it as the server just said, also if it can't be read again. */
  function keep(id: string, { now }: ChangedMeanwhile) {
    queryClient.setQueryData<listTeamExpertRoutinesResponse>(listKey, (list) =>
      list?.status === 200
        ? {
            ...list,
            data: {
              ...list.data,
              routines: list.data.routines.flatMap((routine) =>
                routine.id === id ? (now ?? []) : routine,
              ),
            },
          }
        : list,
    );
  }

  /** What they did themselves is no news to them, also if the list couldn't be read
   *  again. It alone says what somebody takes on. */
  function keepAnswer(answer: TeamExpertRoutine | undefined) {
    if (!answer || !queryClient.getQueryState(listKey)?.isInvalidated) return;
    const { notice } = findListed(answer.id) ?? {};
    keep(answer.id, { now: { ...answer, notice: answer.notice ?? notice } });
    // It still has to be read, and another answer may come meanwhile.
    void queryClient.invalidateQueries({
      queryKey: listKey,
      refetchType: "none",
    });
  }

  function findListed(id: string) {
    const list =
      queryClient.getQueryData<listTeamExpertRoutinesResponse>(listKey);
    return list?.status === 200
      ? list.data.routines.find((one) => one.id === id)
      : undefined;
  }

  function isListed(id: string) {
    const list =
      queryClient.getQueryData<listTeamExpertRoutinesResponse>(listKey);
    return (
      list?.status !== 200 || list.data.routines.some((one) => one.id === id)
    );
  }

  /** `isTold`: whoever asked has shown why already, or will. */
  async function ask<Answer>(
    about: string,
    send: () => Promise<Answer>,
    isTold: (
      error: unknown,
      changed: ChangedMeanwhile | null,
    ) => boolean = () => false,
  ): Promise<{ answer: Answer } | ChangedMeanwhile | null> {
    let outcome: { answer: Answer } | ChangedMeanwhile | null = null;
    let missing: unknown = null;
    setRunning((before) => [...before, about]);
    try {
      try {
        outcome = { answer: await send() };
      } catch (error) {
        const changed = readChanged(error);
        outcome = changed;
        if (changed) keep(about, changed);
        if (error instanceof ApiError && error.status === 404) missing = error;
        else if (!isTold(error, changed)) sayFailed(error);
      }
      // Also after a refusal: somebody else may have changed it.
      await queryClient.invalidateQueries({ queryKey: listKey });
      void queryClient.invalidateQueries({
        queryKey: getListTeamExpertConnectionsQueryKey(...place),
      });
      void queryClient.invalidateQueries({
        queryKey: getGetHomeDashboardQueryKey(),
      });
    } finally {
      setRunning((before) => before.toSpliced(before.indexOf(about), 1));
    }
    if (missing === null) return outcome;
    // The routine, or the expert with it: the list tells.
    if (!isListed(about)) return { now: null };
    sayFailed(missing);
    return null;
  }

  /** Once for each, and never to whoever removed it. */
  function sayGone({ id, title }: TeamExpertRoutine, wasOpen: boolean) {
    if (known.current.has(id)) return;
    known.current.add(id);
    const removed = `“${title}” was removed`;
    toast({ title: wasOpen ? `${removed} while you had it open` : removed });
  }

  return {
    /** Of that routine, or `NEW_ROUTINE`. */
    isPending: (about: string) => running.includes(about),
    sayGone,
    /** They have read it where they had the routine open. */
    knowGone: (id: string) => void known.current.add(id),
    /** `onConflict`: it still asks something, or it isn't the routine they agreed to
     *  any more, for which it gets no reason. It says whether anybody was told. */
    switchOn: async (
      routine: TeamExpertRoutine,
      wanted: SwitchTeamExpertRoutineOnRequest,
      onConflict: (reason: string | null) => boolean,
    ) => {
      const on = await ask(
        routine.id,
        async () =>
          okData(
            await enableTeamExpertRoutine(
              ...place,
              routine.id,
              { version: routine.version, ...wanted },
              request,
            ),
          ),
        (error, changed) =>
          error instanceof ApiError &&
          error.status === 409 &&
          onConflict(changed ? null : error.message),
      );
      if (isGone(on)) sayGone(routine, true);
      const answer = answerOf(on);
      keepAnswer(answer?.routine);
      return answer;
    },
    /** Says whether it has stopped: also when it turns out to be gone. */
    switchOff: async (routine: TeamExpertRoutine, wasOpen: boolean) => {
      const off = await ask(routine.id, async () =>
        okData(await disableTeamExpertRoutine(...place, routine.id, request)),
      );
      if (isGone(off)) {
        sayGone(routine, wasOpen);
        return true;
      }
      const answer = answerOf(off);
      if (!answer) return false;
      keepAnswer(answer);
      toast({ title: `“${routine.title}” is off` });
      return true;
    },
    add: async (wanted: AddTeamExpertRoutineRequest) =>
      answerOf(
        await ask(NEW_ROUTINE, async () =>
          okData(await addTeamExpertRoutine(...place, wanted, request)),
        ),
      ),
    /** Only as long as it is the routine that was shown. `onOther`: it isn't, and
     *  this is how it is now. */
    change: async (
      { id, version }: TeamExpertRoutine,
      wanted: ChangeTeamExpertRoutineRequest,
      onOther: (now: TeamExpertRoutine) => void,
    ) => {
      const saved = await ask(
        id,
        async () =>
          okData(
            await updateTeamExpertRoutine(
              ...place,
              id,
              { ...wanted, version },
              request,
            ),
          ),
        (_, changed) => {
          if (changed?.now) onOther(changed.now);
          return changed !== null;
        },
      );
      keepAnswer(answerOf(saved)?.routine);
      return saved;
    },
    /** As `change`. One that is gone already is as they wanted it. */
    remove: async (
      { id, version, title }: TeamExpertRoutine,
      onOther: (now: TeamExpertRoutine) => void,
    ) => {
      known.current.add(id);
      const removed = await ask(
        id,
        () => removeTeamExpertRoutine(...place, id, { version }, request),
        (_, changed) => {
          if (changed?.now) onOther(changed.now);
          return changed !== null;
        },
      );
      const isRemoved = answerOf(removed) !== null || isGone(removed);
      if (isRemoved) toast({ title: `“${title}” was removed` });
      else known.current.delete(id);
      return isRemoved;
    },
  };
}

export type RoutineRequests = ReturnType<typeof useRoutineRequests>;

function sayFailed(error: unknown) {
  toast({
    title: "That didn't work",
    description: error instanceof Error ? error.message : "Try again.",
    variant: "destructive",
  });
}

function answerOf<Answer>(
  outcome: { answer: Answer } | ChangedMeanwhile | null,
) {
  return outcome && "answer" in outcome ? outcome.answer : null;
}

function isGone(outcome: { answer: unknown } | ChangedMeanwhile | null) {
  return outcome !== null && "now" in outcome && outcome.now === null;
}

/** A refusal comes as the server wrote it, without the dates read. */
function readChanged(error: unknown): ChangedMeanwhile | null {
  if (!(error instanceof ApiError) || error.status !== 409) return null;
  const refusal: TeamExpertRoutineRefusal | null = transformDates(
    error.response,
  );
  return refusal?.code === "routine_changed"
    ? { now: refusal.routine ?? null }
    : null;
}

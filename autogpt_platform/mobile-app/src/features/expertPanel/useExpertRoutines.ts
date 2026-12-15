import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { PLAN_REQUIRED_MESSAGE } from "@/features/chat/chatErrors";
import { ApiError } from "@/lib/api/client";
import { expertActivityKeys, listFollowupSchedules } from "@/lib/api/expertActivity";
import {
  deleteRoutine,
  disableRoutine,
  enableRoutine,
  listRoutines,
  routineKeys,
  type Routine,
} from "@/lib/api/routines";
import { listPausedScheduledChats, scheduledChatKeys } from "@/lib/api/scheduledChats";

import { needsAnswers, routineRows, setUpRoutineText } from "./routineHelpers";

const SWITCH_FAILED = "Couldn't change the routine. Try again.";
const DELETE_FAILED = "Couldn't remove the routine. Try again.";
const NEEDS_ANSWERS = "This routine needs a few answers first. Tap it to set it up in chat.";

interface Args {
  expertID: string;
  isOpen: boolean;
  /** Puts text in the chat's composer and closes the panel. */
  onCompose: (text: string) => void;
}

export function useExpertRoutines({ expertID, isOpen, onCompose }: Args) {
  const queryClient = useQueryClient();
  const [openRoutineID, setOpenRoutineID] = useState<string | null>(null);
  const listKey = routineKeys.list(expertID);
  const routines = useQuery({
    queryKey: listKey,
    queryFn: () => listRoutines(expertID),
    enabled: isOpen,
  });
  const followups = useQuery({
    queryKey: expertActivityKeys.followupSchedules,
    queryFn: listFollowupSchedules,
    enabled: isOpen,
  });
  const paused = useQuery({
    queryKey: scheduledChatKeys.paused,
    queryFn: listPausedScheduledChats,
    enabled: isOpen,
  });

  function patchRoutine(id: string, patch: Partial<Routine>) {
    queryClient.setQueryData<Routine[]>(listKey, (current) =>
      current?.map((routine) => (routine.id === id ? { ...routine, ...patch } : routine)),
    );
  }

  const toggleKey = [...listKey, "toggle"];
  const toggle = useMutation({
    mutationKey: toggleKey,
    // One request at a time, in tap order, so a slow "off" can't land after a later "on".
    scope: { id: `routine-toggle-${expertID}` },
    mutationFn: ({ routine, on }: { routine: Routine; on: boolean }) =>
      on ? enableRoutine(expertID, routine.id) : disableRoutine(expertID, routine.id),
    onMutate({ routine, on }) {
      void queryClient.cancelQueries({ queryKey: listKey, exact: true });
      patchRoutine(routine.id, { enabled: on });
    },
    onError(_error, { routine }) {
      patchRoutine(routine.id, { enabled: routine.enabled });
    },
    onSuccess(updated) {
      patchRoutine(updated.id, updated);
    },
    onSettled() {
      void queryClient.invalidateQueries({ queryKey: ["schedules"] });
      // The last toggle to finish reads the list back, so the switches show what the server kept.
      if (queryClient.isMutating({ mutationKey: toggleKey }) <= 1) {
        void queryClient.invalidateQueries({ queryKey: listKey, exact: true });
      }
    },
  });
  const remove = useMutation({
    mutationFn: (routine: Routine) => deleteRoutine(expertID, routine.id),
    onSuccess(_result, routine) {
      queryClient.setQueryData<Routine[]>(listKey, (current) =>
        current?.filter((item) => item.id !== routine.id),
      );
      setOpenRoutineID((id) => (id === routine.id ? null : id));
      void queryClient.invalidateQueries({ queryKey: ["schedules"] });
    },
  });

  const rows = routineRows({
    routines: routines.data ?? [],
    followups: followups.data ?? [],
    paused: paused.data ?? [],
  });

  function setEnabled(routine: Routine, on: boolean) {
    if (on && needsAnswers(routine)) {
      onCompose(setUpRoutineText(routine));
      return;
    }
    remove.reset();
    toggle.mutate({ routine, on });
  }

  function removeRoutine(routine: Routine) {
    toggle.reset();
    remove.mutate(routine);
  }

  function errorText() {
    if (remove.isError) return DELETE_FAILED;
    if (!toggle.isError) return null;
    const error = toggle.error;
    if (!(error instanceof ApiError)) return SWITCH_FAILED;
    if (error.status === 402) return PLAN_REQUIRED_MESSAGE;
    if (error.status === 409) return NEEDS_ANSWERS;
    // Worded for the person reading it: a routine that can't run as it is.
    if (error.status === 400) return error.message;
    return SWITCH_FAILED;
  }

  function close() {
    setOpenRoutineID(null);
  }

  return {
    isLoading: routines.isPending,
    hasFailed: routines.isError && routines.data === undefined,
    retry: routines.refetch,
    rows,
    openRow: rows.find((row) => row.routine.id === openRoutineID) ?? null,
    open: setOpenRoutineID,
    close,
    setEnabled,
    remove: removeRoutine,
    isRemoving: remove.isPending,
    error: errorText(),
  };
}

import { useMutation, useQuery, useQueryClient, type Mutation } from "@tanstack/react-query";
import { useRef, useState } from "react";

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
import { getTimezone, preferenceKeys } from "@/lib/api/preferences";
import { listPausedScheduledChats, scheduledChatKeys } from "@/lib/api/scheduledChats";
import { phoneTimezone } from "@/features/settings/notificationHelpers";

import { needsAnswers, routineRows, setUpRoutineText } from "./routineHelpers";

const SWITCH_FAILED = "Couldn't change the routine. Try again.";
const DELETE_FAILED = "Couldn't remove the routine. Try again.";
const NEEDS_ANSWERS = "This routine needs a few answers first. Tap it to set it up in chat.";

interface ToggleVars {
  routine: Routine;
  on: boolean;
}

interface Args {
  /** Null for Otto's own routines. */
  expertID: string | null;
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
  const timezone = useQuery({
    queryKey: preferenceKeys.timezone,
    queryFn: getTimezone,
    enabled: isOpen,
  });

  function patchRoutine(id: string, patch: Partial<Routine>) {
    queryClient.setQueryData<Routine[]>(listKey, (current) =>
      current?.map((routine) => (routine.id === id ? { ...routine, ...patch } : routine)),
    );
  }

  // Each routine's switch as the server last confirmed it, for a failed tap to
  // go back to; a queued tap's own row only holds the tap before it.
  const confirmed = useRef(new Map<string, boolean>());
  const toggleKey = [...listKey, "toggle"];
  // Toggles and deletes share one queue per expert, sent in tap order, so a
  // slow reply can't land after a later tap's request.
  const scope = { id: `routine-changes-${expertID ?? "otto"}` };

  /** Whether this is the only toggle of the routine still waiting or in flight. */
  function isNewestToggle(routineID: string) {
    const pending = queryClient.isMutating({
      mutationKey: toggleKey,
      predicate: (mutation: Mutation<unknown, unknown, unknown>) =>
        (mutation.state.variables as ToggleVars | undefined)?.routine.id === routineID,
    });
    return pending <= 1;
  }

  /** Reads the list back once nothing else queued for this expert can still change it. */
  function readListBack() {
    const queued = queryClient.isMutating({
      predicate: (mutation: Mutation<unknown, unknown, unknown>) =>
        mutation.options.scope?.id === scope.id,
    });
    if (queued <= 1) void queryClient.invalidateQueries({ queryKey: listKey, exact: true });
  }

  const toggle = useMutation({
    mutationKey: toggleKey,
    scope,
    mutationFn: ({ routine, on }: ToggleVars) =>
      on ? enableRoutine(expertID, routine.id) : disableRoutine(expertID, routine.id),
    onMutate({ routine, on }) {
      void queryClient.cancelQueries({ queryKey: listKey, exact: true });
      if (isNewestToggle(routine.id)) confirmed.current.set(routine.id, routine.enabled);
      patchRoutine(routine.id, { enabled: on });
    },
    // A later tap's switch position stands until its own request answers.
    onError(_error, { routine }) {
      if (!isNewestToggle(routine.id)) return;
      const enabled = confirmed.current.get(routine.id) ?? routine.enabled;
      patchRoutine(routine.id, { enabled });
    },
    onSuccess(updated) {
      confirmed.current.set(updated.id, updated.enabled);
      if (isNewestToggle(updated.id)) patchRoutine(updated.id, updated);
    },
    onSettled() {
      void queryClient.invalidateQueries({ queryKey: ["schedules"] });
      readListBack();
    },
  });
  const remove = useMutation({
    scope,
    mutationFn: (routine: Routine) => deleteRoutine(expertID, routine.id),
    onMutate() {
      void queryClient.cancelQueries({ queryKey: listKey, exact: true });
    },
    onSuccess(_result, routine) {
      queryClient.setQueryData<Routine[]>(listKey, (current) =>
        current?.filter((item) => item.id !== routine.id),
      );
      setOpenRoutineID((id) => (id === routine.id ? null : id));
      void queryClient.invalidateQueries({ queryKey: ["schedules"] });
    },
    onSettled: readListBack,
  });

  const rows = routineRows({
    routines: routines.data ?? [],
    followups: followups.data ?? [],
    paused: paused.data ?? [],
    accountZone: timezone.data?.timezone ?? null,
    phoneZone: phoneTimezone(),
  });

  // Without the pause list, a routine a failure streak stopped would read as on.
  const hasFailed =
    (routines.isError && routines.data === undefined) ||
    (paused.isError && paused.data === undefined);

  // A server from before Otto's routines had a route of their own.
  const isUnavailable =
    expertID === null &&
    routines.data === undefined &&
    routines.error instanceof ApiError &&
    routines.error.status === 404;

  function retry() {
    void routines.refetch();
    void paused.refetch();
  }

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
    // Rows wait for the pause list too, so none opens without its pause state.
    isLoading: routines.isPending || paused.isPending,
    isUnavailable,
    hasFailed,
    retry,
    rows,
    openRow: hasFailed ? null : (rows.find((row) => row.routine.id === openRoutineID) ?? null),
    open: setOpenRoutineID,
    close,
    setEnabled,
    remove: removeRoutine,
    isRemoving: remove.isPending,
    error: errorText(),
  };
}

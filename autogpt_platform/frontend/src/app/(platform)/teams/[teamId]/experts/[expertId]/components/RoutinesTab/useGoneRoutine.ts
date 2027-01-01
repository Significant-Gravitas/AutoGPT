import { useEffect, useState } from "react";

import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";

import type { RoutineDialog, RoutineManaging } from "./useRoutineManaging";
import type { useRoutinesTab } from "./useRoutinesTab";

/** When the routine that is open, or that a dialog is about, is removed meanwhile:
 *  what was open closes, and says why. */
export function useGoneRoutine(
  tab: ReturnType<typeof useRoutinesTab>,
  { dialog, closeDialog, requests }: RoutineManaging,
) {
  const about = dialog && "id" in dialog ? dialog.id : tab.openID;
  const routine = tab.find(about)?.routine;
  const [last, setLast] = useState<TeamExpertRoutine | null>(null);
  if (routine && routine !== last) setLast(routine);

  const isGone = tab.routines !== null && !routine && last?.id === about;
  const gone = isGone ? last : null;
  const goneID = gone?.id ?? null;
  // What was typed there may still be wanted, so its form decides.
  const isFormsTurn = dialog?.kind === "change";

  /** They have read it where it was open. */
  function leave() {
    if (!gone) return;
    requests.knowGone(gone.id);
    if (dialog && isAbout(dialog, gone.id)) closeDialog(dialog);
    tab.closeRoutine(gone.id);
  }

  function sayAndLeave() {
    if (!gone) return;
    requests.sayGone(gone, true);
    leave();
  }

  useEffect(() => {
    if (goneID !== null && !isFormsTurn) sayAndLeave();
  }, [goneID, isFormsTurn]);

  return {
    /** As it was. Null while nothing is gone. */
    shown: gone && tab.show(gone),
    leave,
    sayAndLeave,
  };
}

export type GoneRoutine = ReturnType<typeof useGoneRoutine>;

/** Another one's notice stays: it says what somebody has taken on. */
function isAbout(dialog: RoutineDialog, id: string) {
  if (dialog.kind === "add") return false;
  return (dialog.kind === "new-notice" ? dialog.routine.id : dialog.id) === id;
}

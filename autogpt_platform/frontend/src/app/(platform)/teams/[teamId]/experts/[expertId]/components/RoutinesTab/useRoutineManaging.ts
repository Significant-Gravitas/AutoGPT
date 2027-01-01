import { useEffect, useState } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";

import { useRoutineRequests } from "./useRoutineRequests";

export interface NewNotice {
  kind: "new-notice";
  routine: TeamExpertRoutine;
  notice: string;
}

// Each opening is an object of its own, so that a late answer knows whether the
// dialog it was asked from still stands there.
export type RoutineDialog =
  | { kind: "add" }
  | { kind: "switch-on" | "take-over" | "change" | "remove"; id: string }
  | NewNotice;

interface Dialogs {
  open: RoutineDialog | null;
  /** Came while another dialog was open, and show once that is closed. */
  waiting: NewNotice[];
}

interface Args {
  expert: TeamExpert;
  isTabOpen: boolean;
  openRoutine: (id: string) => void;
}

/** What somebody who manages the expert can do on the tab, and the dialog that
 *  asks about it. The page holds it: an answer that comes after they left the tab
 *  still has to show what they took on. */
export function useRoutineManaging({ expert, isTabOpen, openRoutine }: Args) {
  const requests = useRoutineRequests(expert);
  const [{ open: dialog }, setDialogs] = useState<Dialogs>({
    open: null,
    waiting: [],
  });

  // What else was open goes with the tab.
  useEffect(() => {
    if (isTabOpen) return;
    setDialogs((now) =>
      now.open === null || now.open.kind === "new-notice" ? now : closed(now),
    );
  }, [isTabOpen]);

  function setDialog(open: RoutineDialog | null) {
    setDialogs(({ waiting }) => ({ open, waiting }));
  }

  /** Closes that one, and not another that was opened since. */
  function closeDialog(from: RoutineDialog) {
    setDialogs((now) => (now.open === from ? closed(now) : now));
  }

  /** What somebody takes on is never left out, and never takes the place of what
   *  they opened since. */
  function showNewNotice(
    from: RoutineDialog,
    routine: TeamExpertRoutine,
    notice: string,
  ) {
    const next: NewNotice = { kind: "new-notice", routine, notice };
    setDialogs((now) =>
      now.open === null || now.open === from
        ? { ...now, open: next }
        : { ...now, waiting: [...now.waiting, next] },
    );
  }

  /** A new one is off, so it asks at once, unless they have gone on. */
  function askAfterAdding(from: RoutineDialog, { id }: TeamExpertRoutine) {
    setDialogs((now) =>
      now.open === from ? { ...now, open: { kind: "switch-on", id } } : now,
    );
  }

  /** `isOpened`: where the routine is opened, and not in its row. */
  function toggle(routine: TeamExpertRoutine, isOpened: boolean) {
    if (routine.enabled) void requests.switchOff(routine, isOpened);
    else switchOn(routine);
  }

  function switchOn({ id, asks }: TeamExpertRoutine) {
    if (asks.length === 0) return setDialog({ kind: "switch-on", id });
    // Its questions come first: they stand where it is opened.
    setDialog(null);
    openRoutine(id);
  }

  return {
    requests,
    dialog,
    closeDialog,
    toggle,
    add: () => setDialog({ kind: "add" }),
    switchOn,
    showNewNotice,
    askAfterAdding,
    takeOver: (id: string) => setDialog({ kind: "take-over", id }),
    change: (id: string) => setDialog({ kind: "change", id }),
    remove: (id: string) => setDialog({ kind: "remove", id }),
  };
}

function closed({ waiting }: Dialogs): Dialogs {
  return { open: waiting[0] ?? null, waiting: waiting.slice(1) };
}

export type RoutineManaging = ReturnType<typeof useRoutineManaging>;

/** For the row and the opened routine of somebody who manages it. */
export type Manage = RoutineManaging & {
  /** Why nothing can be added, switched on or taken over: the company's plan has
   *  stopped. Null while it hasn't. */
  offReason: string | null;
};

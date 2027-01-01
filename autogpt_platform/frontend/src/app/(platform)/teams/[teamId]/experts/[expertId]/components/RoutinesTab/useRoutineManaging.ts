import { useState } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";

import { useRoutineRequests } from "./useRoutineRequests";

type RoutineDialog =
  | { kind: "add" }
  | { kind: "switch-on" | "take-over" | "change" | "remove"; id: string }
  | { kind: "new-notice"; id: string; notice: string };

interface Args {
  expert: TeamExpert;
  openRoutine: (id: string) => void;
}

/** What somebody who manages the expert can do on the tab, and the dialog that
 *  asks about it. */
export function useRoutineManaging({ expert, openRoutine }: Args) {
  const requests = useRoutineRequests(expert);
  const [dialog, setDialog] = useState<RoutineDialog | null>(null);

  function toggle(routine: TeamExpertRoutine) {
    if (routine.enabled) void requests.switchOff(routine);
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
    closeDialog: () => setDialog(null),
    toggle,
    add: () => setDialog({ kind: "add" }),
    switchOn,
    showNewNotice: (id: string, notice: string) =>
      setDialog({ kind: "new-notice", id, notice }),
    takeOver: (id: string) => setDialog({ kind: "take-over", id }),
    change: (id: string) => setDialog({ kind: "change", id }),
    remove: (id: string) => setDialog({ kind: "remove", id }),
  };
}

export type RoutineManaging = ReturnType<typeof useRoutineManaging>;

/** For the row and the opened routine of somebody who manages it. */
export type Manage = RoutineManaging & {
  /** Why nothing can be added, switched on or taken over: the company's plan has
   *  stopped. Null while it hasn't. */
  offReason: string | null;
};

import { useState } from "react";

import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";

import type { RoutineRequests } from "./useRoutineRequests";

interface Args {
  routine: TeamExpertRoutine;
  requests: RoutineRequests;
  onRemoved: () => void;
}

/** Removes the routine they saw. Once it is another, the press only leads to how
 *  it is now, and the next one agrees to that. */
export function useRemove({ routine, requests, onRemoved }: Args) {
  const [opened] = useState(routine);
  const [agreed, setAgreed] = useState(tellApart(routine));
  const [stops, setStops] = useState(0);

  function holdBack(now: TeamExpertRoutine) {
    setAgreed(tellApart(now));
    setStops((count) => count + 1);
  }

  async function remove() {
    if (tellApart(routine) !== agreed) return holdBack(routine);
    if (await requests.remove(routine, holdBack)) onRemoved();
  }

  return {
    isOther: tellApart(routine) !== tellApart(opened),
    isPromptOther: routine.prompt !== opened.prompt,
    stops,
    remove,
  };
}

/** Its version doesn't stand for whether it runs. */
function tellApart({ version, enabled, stopped_by }: TeamExpertRoutine) {
  return JSON.stringify([version, enabled, stopped_by]);
}

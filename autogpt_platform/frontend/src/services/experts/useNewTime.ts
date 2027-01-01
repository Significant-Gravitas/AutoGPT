import { useState } from "react";

import { readZoned, sayLeftOut } from "./reader-dates";
import { hasPassed, proposeNewTime } from "./routine-once";

/** The new time of a routine that runs once and whose own has passed: tomorrow at
 *  its hour until another is picked. `timeZone` is the reader's, and null until it
 *  is known: until then none can be set. */
export function useNewTime(
  runAt: Date | string | null | undefined,
  timeZone: string | null,
) {
  const [picked, setPicked] = useState<string | null>(null);
  const old = runAt ? new Date(runAt) : null;
  const isNeeded = old !== null && hasPassed(old);
  if (!isNeeded || timeZone === null) {
    return {
      isNeeded,
      field: null,
      newTime: undefined,
      isReady: !isNeeded,
      reset,
    };
  }

  const value = picked ?? proposeNewTime(old, new Date(), timeZone);
  const newTime = readZoned(value, timeZone) ?? undefined;
  const isTooLate = newTime !== undefined && hasPassed(newTime);

  function reset() {
    setPicked(null);
  }

  return {
    isNeeded,
    /** For the `NewTimeField`; null while none can be set. */
    field: {
      value,
      onChange: (next: string | undefined) => setPicked(next ?? ""),
      error: isTooLate
        ? "That time has already passed. Give a future one."
        : (sayLeftOut(value, timeZone) ?? undefined),
    },
    newTime,
    isReady: newTime !== undefined && !isTooLate,
    reset,
  };
}

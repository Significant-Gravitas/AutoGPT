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
  const { time, error } = checkTime(value, timeZone);

  function reset() {
    setPicked(null);
  }

  return {
    isNeeded,
    /** For the `NewTimeField`; null while none can be set. */
    field: {
      value,
      onChange: (next: string | undefined) => setPicked(next ?? ""),
      error,
    },
    newTime: time,
    isReady: time !== undefined,
    reset,
  };
}

/** A time that was picked for a single run, as "2027-01-01T06:00" in that time zone:
 *  the moment when it can be taken, and why not when it can't. Neither while none is
 *  picked. */
export function checkTime(
  picked: string,
  timeZone: string,
): { time?: Date; error?: string } {
  const time = readZoned(picked, timeZone);
  if (time === null)
    return { error: sayLeftOut(picked, timeZone) ?? undefined };
  return hasPassed(time)
    ? { error: "That time has already passed. Give a future one." }
    : { time };
}

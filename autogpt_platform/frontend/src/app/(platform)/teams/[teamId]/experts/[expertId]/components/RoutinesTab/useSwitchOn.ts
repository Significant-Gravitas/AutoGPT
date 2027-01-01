import { useEffect, useRef, useState } from "react";

import type { TeamExpertConnection } from "@/app/api/__generated__/models/teamExpertConnection";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { toast } from "@/components/molecules/Toast/use-toast";
import { hasPassed, proposeNewTime } from "@/services/experts/routine-once";

import { readZoned, sayLeftOut } from "../../dates";
import type { RoutineRequests } from "./useRoutineRequests";

interface Args {
  routine: TeamExpertRoutine;
  connections: TeamExpertConnection[] | null;
  isTakeOver: boolean;
  timeZone: string;
  requests: RoutineRequests;
  onClose: () => void;
  onNewNotice: (routine: TeamExpertRoutine, notice: string) => void;
}

export function useSwitchOn({
  routine,
  connections,
  isTakeOver,
  timeZone,
  requests,
  onClose,
  onNewNotice,
}: Args) {
  const [picked, setPicked] = useState<string | null>(null);
  // One that runs once, whose time has passed, runs only with another.
  const runAt = routine.run_at ? new Date(routine.run_at) : null;
  const needsNewTime = runAt !== null && hasPassed(runAt);
  const wanted = needsNewTime
    ? (picked ?? proposeNewTime(runAt, new Date(), timeZone))
    : "";
  const newTime = readZoned(wanted, timeZone);
  const isTooLate = newTime !== null && hasPassed(newTime);
  // Null until they tick something: until then it is what the routine has.
  const [choice, setChoice] = useState<string[] | null>(null);
  const [known, setKnown] = useState(connections);
  const [removed, setRemoved] = useState<TeamExpertConnection[]>([]);
  // Somebody may take one from the expert while this is open.
  if (connections !== known) {
    setKnown(connections);
    const wasTicked = choice ?? routine.connection_ids ?? [];
    const gone = connections
      ? (known ?? []).filter(
          ({ id }) =>
            id !== null &&
            wasTicked.includes(id) &&
            !connections.some((one) => one.id === id),
        )
      : [];
    if (gone.length > 0) setRemoved([...removed, ...gone]);
  }
  // A late answer finds the dialog closed.
  const isOpen = useRef(true);
  useEffect(() => {
    isOpen.current = true;
    return () => {
      isOpen.current = false;
    };
  }, []);
  const [refused, setRefused] = useState<{
    version: string;
    reason: string;
  } | null>(null);
  const used = listThere(routine.connection_ids, connections);
  const ticked = choice ? listThere(choice, connections) : used;
  const isOtherChoice = !isTakeOver && !isSame(ticked, used);

  function tick(id: string) {
    setChoice(
      ticked.includes(id)
        ? ticked.filter((one) => one !== id)
        : [...ticked, id],
    );
  }

  async function switchOn() {
    const isKept = isTakeOver || connections === null;
    const on = await requests.switchOn(
      routine,
      {
        version: routine.version,
        ...(isKept ? {} : { connection_ids: ticked }),
        ...(newTime ? { run_at: newTime } : {}),
      },
      (reason) => {
        setRefused({ version: routine.version, reason });
        return isOpen.current;
      },
    );
    if (!on) return;
    if (isOtherChoice) return onNewNotice(on.routine, on.notice);
    toast({
      title: isTakeOver ? "It's yours now" : `“${routine.title}” is on`,
      description: "You're responsible for it.",
      variant: "success",
    });
    onClose();
  }

  return {
    ticked,
    tick,
    isOtherChoice,
    /** Ticked here, and taken from the expert since. */
    removed,
    /** The field for it, or null when it needs none. */
    newTime: needsNewTime
      ? {
          value: wanted,
          setValue: (value: string | undefined) => setPicked(value ?? ""),
          error: isTooLate
            ? "That time has already passed. Give a future one."
            : sayLeftOut(wanted, timeZone),
        }
      : null,
    canSwitchOn: !needsNewTime || (newTime !== null && !isTooLate),
    refusal: refused && explainRefusal(refused, routine),
    switchOn,
  };
}

// The list was read again after the refusal, so a changed routine shows as it is.
function explainRefusal(
  refused: { version: string; reason: string },
  { version }: TeamExpertRoutine,
) {
  return refused.version === version
    ? refused.reason
    : "It has changed since you opened this. Here is how it is now.";
}

function listThere(
  ids: string[] | null | undefined,
  connections: TeamExpertConnection[] | null,
) {
  const has = new Set(connections?.map(({ id }) => id));
  return (ids ?? []).filter((id) => has.has(id));
}

function isSame(some: string[], others: string[]) {
  return (
    some.length === others.length && some.every((id) => others.includes(id))
  );
}

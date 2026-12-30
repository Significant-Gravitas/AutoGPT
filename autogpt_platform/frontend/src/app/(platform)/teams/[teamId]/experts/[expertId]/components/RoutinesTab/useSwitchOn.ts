import { useState } from "react";

import type { TeamExpertConnection } from "@/app/api/__generated__/models/teamExpertConnection";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { toast } from "@/components/molecules/Toast/use-toast";

import type { RoutineRequests } from "./useRoutineRequests";

interface Args {
  routine: TeamExpertRoutine;
  connections: TeamExpertConnection[] | null;
  isTakeOver: boolean;
  requests: RoutineRequests;
  onClose: () => void;
  onNewNotice: (notice: string) => void;
}

export function useSwitchOn({
  routine,
  connections,
  isTakeOver,
  requests,
  onClose,
  onNewNotice,
}: Args) {
  // Null until they tick something: until then it is what the routine has.
  const [choice, setChoice] = useState<string[] | null>(null);
  const [refused, setRefused] = useState<{
    version: string;
    reason: string;
  } | null>(null);
  const used = listUsed(routine, connections);
  const ticked = choice ?? used;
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
      },
      (reason) => setRefused({ version: routine.version, reason }),
    );
    if (!on) return;
    if (isOtherChoice) return onNewNotice(on.notice);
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

function listUsed(
  { connection_ids }: TeamExpertRoutine,
  connections: TeamExpertConnection[] | null,
) {
  const has = new Set(connections?.map(({ id }) => id));
  return (connection_ids ?? []).filter((id) => has.has(id));
}

function isSame(some: string[], others: string[]) {
  return (
    some.length === others.length && some.every((id) => others.includes(id))
  );
}

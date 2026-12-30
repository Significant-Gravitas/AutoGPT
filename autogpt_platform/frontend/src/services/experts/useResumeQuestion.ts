import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { readPause } from "./read-pause";

interface Args {
  expertID: string;
  isPending: boolean;
  /** Says whether that worked. */
  resume: () => Promise<boolean>;
}

/** "Resume" acts at once after a pause by the weekly budget, and asks first
 *  after one that somebody wanted. */
export function useResumeQuestion({ expertID, isPending, resume }: Args) {
  const queryClient = useQueryClient();
  const [isReading, setIsReading] = useState(false);
  const [isOpen, setIsOpen] = useState(false);
  const [whoPausedIt, setWhoPausedIt] = useState<string | null>(null);

  async function press() {
    setIsReading(true);
    const pause = await readPause(queryClient, expertID);
    setIsReading(false);
    if (pause.isByBudget) return void resume();
    setWhoPausedIt(pause.whoPausedIt);
    setIsOpen(true);
  }

  return {
    press,
    isReading,
    /** For `ResumeTeamExpertDialog`. */
    question: {
      whoPausedIt,
      isOpen,
      isPending,
      onOpenChange: setIsOpen,
      onResume: async () => {
        if (await resume()) setIsOpen(false);
      },
    },
  };
}

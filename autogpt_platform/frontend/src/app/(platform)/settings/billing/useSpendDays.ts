import { useState } from "react";

import { useNowMinute } from "@/hooks/useNowMinute";

import { describeDays, type ChosenDays, type DaysChoice } from "./spend-days";
import { useOrgDetails } from "@/services/org-team/useOrgDetails";

export function useSpendDays(orgName: string) {
  const now = new Date(useNowMinute());
  const { madeAt } = useOrgDetails();
  const [choice, setChoice] = useState<DaysChoice>("this-month");
  const [chosen, setChosen] = useState<ChosenDays | null>(null);

  function chooseDays(days: ChosenDays) {
    setChosen(days);
    setChoice("chosen");
  }

  return {
    now,
    madeAt,
    choice,
    days: describeDays({ choice, chosen, now, orgName, madeAt }),
    setChoice,
    chooseDays,
    // Undefined once the days reach back to the start.
    showEarlier:
      choice === "since-start" ? undefined : () => setChoice("since-start"),
  };
}

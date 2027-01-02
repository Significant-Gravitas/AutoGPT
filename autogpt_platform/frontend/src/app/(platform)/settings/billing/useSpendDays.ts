import { useState } from "react";

import { useNowMinute } from "@/hooks/useNowMinute";

import { describeDays, type DaysChoice, type PickedDays } from "./spend-days";
import { useOrgDetails } from "@/services/org-team/useOrgDetails";

export function useSpendDays(orgName: string) {
  const now = new Date(useNowMinute());
  const { madeAt } = useOrgDetails();
  const [choice, setChoice] = useState<DaysChoice>("this-month");
  const [chosen, setChosen] = useState<PickedDays | null>(null);

  function chooseDays(days: PickedDays) {
    setChosen(days);
    setChoice("chosen");
  }

  const days = describeDays({ choice, chosen, now, orgName, madeAt });

  // Nothing comes before the organization.
  const hasEarlier =
    days.from !== undefined && !(madeAt && days.from <= madeAt);

  // Days that ended before today still end there.
  function showEarlier() {
    if (days.to) chooseDays({ to: days.to });
    else setChoice("since-start");
  }

  return {
    now,
    madeAt,
    choice,
    days,
    setChoice,
    chooseDays,
    // Undefined once the days reach back to the start.
    showEarlier: hasEarlier ? showEarlier : undefined,
  };
}

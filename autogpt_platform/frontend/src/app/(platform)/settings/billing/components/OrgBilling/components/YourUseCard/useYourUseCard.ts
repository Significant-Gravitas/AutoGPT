import { startOfMonth } from "date-fns";

import { useNowMinute } from "@/hooks/useNowMinute";

import { useOrgSpend } from "@/services/org-team/useOrgSpend";
import { formatCents } from "@/lib/money";
import { useAutopilotUsageCard } from "../../../SubscriptionTab/AutopilotUsageCard/useAutopilotUsageCard";
import { sumOf, teamsOf } from "../SpendCard/spend-scope";

// Always this month, whatever days a card below shows.
export function useYourUseCard() {
  const { today, week, unlimited, isLoading } = useAutopilotUsageCard();
  const month = useOrgSpend({ from: startOfMonth(useNowMinute()) });
  const yours = teamsOf(month.data?.teams ?? [], (person) => person.is_you);

  return {
    windows: [today, week].filter((window) => window !== null),
    unlimited,
    month: month.isError ? null : formatCents(sumOf(yours)),
    isLoading: isLoading || month.isLoading,
  };
}

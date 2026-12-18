import {
  getGetExpertQueryKey,
  getListExpertsQueryKey,
  useUpdateExpertBudget,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { Expert } from "@/app/api/__generated__/models/expert";
import { toast } from "@/components/molecules/Toast/use-toast";
import { CREDITS_PER_USD, parseUsdToCredits } from "@/lib/credits";
import { useQueryClient } from "@tanstack/react-query";
import { FormEvent, useEffect, useRef, useState } from "react";

export const WEEKLY_BUDGET_MAX_CREDITS = 1_000_000;

interface Args {
  expert: Expert;
  open: boolean;
  onClose: () => void;
}

function toUsdInput(credits: number | null | undefined) {
  if (credits == null) return "";
  const dollars = credits / CREDITS_PER_USD;
  return Number.isInteger(dollars) ? String(dollars) : dollars.toFixed(2);
}

// An empty box means "not set"; anything else must be a dollar amount.
function parseField(value: string) {
  const trimmed = value.trim();
  const credits = trimmed
    ? parseUsdToCredits(trimmed, WEEKLY_BUDGET_MAX_CREDITS)
    : null;
  return { credits, isInvalid: trimmed.length > 0 && credits === null };
}

export function useEditBudgetDialog({ expert, open, onClose }: Args) {
  const queryClient = useQueryClient();
  const [value, setValueState] = useState(() =>
    toUsdInput(expert.weekly_budget),
  );
  // `expert.weekly_budget` is the budget in effect (it falls back to a
  // default when none is stored), so "unchanged" cannot be judged by
  // comparing against it: track whether the owner actually edited the box.
  const [weeklyTouched, setWeeklyTouched] = useState(false);
  function setValue(next: string) {
    setWeeklyTouched(true);
    setValueState(next);
  }
  const [dailyValue, setDailyValue] = useState(() =>
    toUsdInput(expert.daily_budget),
  );
  const [fiveHourValue, setFiveHourValue] = useState(() =>
    toUsdInput(expert.five_hour_budget),
  );

  // Copy the saved caps into the drafts only when the dialog opens. A
  // background refetch (a reset, a run finishing) must not wipe what the
  // owner is typing.
  const expertRef = useRef(expert);
  expertRef.current = expert;
  useEffect(() => {
    if (!open) return;
    const current = expertRef.current;
    setValueState(toUsdInput(current.weekly_budget));
    setWeeklyTouched(false);
    setDailyValue(toUsdInput(current.daily_budget));
    setFiveHourValue(toUsdInput(current.five_hour_budget));
  }, [open]);

  const weekly = parseField(value);
  const daily = parseField(dailyValue);
  const fiveHour = parseField(fiveHourValue);
  const isInvalid = weekly.isInvalid || daily.isInvalid || fiveHour.isInvalid;

  const { mutate, isPending } = useUpdateExpertBudget({
    mutation: {
      onSuccess: () => {
        queryClient.invalidateQueries({
          queryKey: getGetExpertQueryKey(expert.id),
        });
        queryClient.invalidateQueries({ queryKey: getListExpertsQueryKey() });
        toast({ title: "Budget updated" });
        onClose();
      },
      onError: () => {
        toast({
          title: "Could not update the budget",
          description: "Please try again.",
          variant: "destructive",
        });
      },
    },
  });

  function save(event: FormEvent) {
    event.preventDefault();
    if (isInvalid || isPending) return;
    // Send only the caps the owner changed, so saving one never rewrites
    // the others.
    const data: {
      weekly_budget?: number | null;
      daily_budget?: number | null;
      five_hour_budget?: number | null;
    } = {};
    if (weeklyTouched) {
      data.weekly_budget = weekly.credits;
    }
    if (daily.credits !== (expert.daily_budget ?? null)) {
      data.daily_budget = daily.credits;
    }
    if (fiveHour.credits !== (expert.five_hour_budget ?? null)) {
      data.five_hour_budget = fiveHour.credits;
    }
    if (Object.keys(data).length === 0) {
      onClose();
      return;
    }
    mutate({ expertId: expert.id, data });
  }

  return {
    value,
    setValue,
    dailyValue,
    setDailyValue,
    fiveHourValue,
    setFiveHourValue,
    weeklyInvalid: weekly.isInvalid,
    dailyInvalid: daily.isInvalid,
    fiveHourInvalid: fiveHour.isInvalid,
    isInvalid,
    isPending,
    save,
  };
}

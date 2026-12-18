"use client";

import { Expert } from "@/app/api/__generated__/models/expert";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { creditsToUsdLabel } from "@/lib/credits";
import { SpendMeter } from "../../components/ExpertTeamCard/components/SpendMeter";
import { getShortWindowSpend, ShortSpendWindow } from "../../helpers";
import { useResetBudgetWindow } from "./useResetBudgetWindow";

const COPY: Record<
  ShortSpendWindow,
  { title: string; label: string; period: string }
> = {
  day: { title: "Daily", label: "Daily spend", period: "today" },
  fivehour: {
    title: "5-hour",
    label: "5-hour spend",
    period: "in this 5-hour block",
  },
};

/** The generated client types the timestamp as `Date`, but the JSON body keeps
 *  it as an ISO string; `new Date()` accepts either. */
function formatResetTime(resetsAt: Date | string | null) {
  if (!resetsAt) return null;
  const date = new Date(resetsAt);
  if (Number.isNaN(date.getTime())) return null;
  // A reset time already in the past means the page is showing a window that
  // has rolled over since it loaded; say nothing rather than something stale.
  if (date.getTime() <= Date.now()) return null;
  return date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

interface Props {
  expert: Expert;
  window: ShortSpendWindow;
  color?: string;
}

/** One optional spend cap (daily or 5-hour): its meter, when it rolls over,
 *  and a button to clear the counter now. Renders nothing without a cap. */
export function ShortWindowMeter({ expert, window, color }: Props) {
  const spend = getShortWindowSpend(expert, window);
  const { reset, isPending } = useResetBudgetWindow(expert, window);
  if (!spend) return null;

  const copy = COPY[window];
  const resetTime = formatResetTime(spend.resetsAt);
  const isFull = spend.spent >= spend.budget;

  return (
    <div className="flex flex-col gap-1.5 tabular-nums">
      <div className="flex items-center justify-between gap-2">
        <Text
          variant="small"
          weight="medium"
          tone={color ? "inherit" : "secondary"}
        >
          {copy.title}
          {resetTime
            ? ` · ${isFull ? "paused until" : "resets at"} ${resetTime}`
            : null}
        </Text>
        <div className="flex items-center gap-1">
          <Text variant="small" tone={color ? "inherit" : "secondary"}>
            {`${creditsToUsdLabel(spend.spent)} / ${creditsToUsdLabel(spend.budget)}`}
          </Text>
          <Button
            type="button"
            variant="ghost"
            size="small"
            aria-label={`Reset ${copy.title.toLowerCase()} spend`}
            tone={color ? "inherit" : undefined}
            loading={isPending}
            disabled={spend.spent === 0}
            onClick={reset}
          >
            Reset
          </Button>
        </div>
      </div>
      <SpendMeter
        spent={spend.spent}
        budget={spend.budget}
        color={color}
        span={{ label: copy.label, period: copy.period }}
      />
    </div>
  );
}

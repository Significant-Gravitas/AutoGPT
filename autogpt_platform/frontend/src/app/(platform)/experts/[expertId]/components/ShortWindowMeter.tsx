"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { Expert } from "@/app/api/__generated__/models/expert";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { creditsToUsdLabel } from "@/lib/credits";
import { SpendMeter } from "../../components/ExpertTeamCard/components/SpendMeter";
import {
  formatResetTime,
  getShortWindowSpend,
  ShortSpendWindow,
} from "../../helpers";
import { useResetBudgetWindow } from "./useResetBudgetWindow";

const COPY: Record<
  ShortSpendWindow,
  { title: string; label: string; period: string }
> = {
  day: { title: "Daily", label: "Daily spend", period: "today" },
  fivehour: {
    title: "5-hour",
    label: "5-hour spend",
    period: "in this 5-hour window",
  },
};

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
  const { offReason } = useOrgWork();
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
            ? ` · ${isFull ? "limit reached, resets at" : "resets at"} ${resetTime}`
            : null}
        </Text>
        <div className="flex items-center gap-1">
          <Text variant="small" tone={color ? "inherit" : "secondary"}>
            {`${creditsToUsdLabel(spend.spent)} / ${creditsToUsdLabel(spend.budget)}`}
          </Text>
          <WorkButton
            offReason={offReason}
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
          </WorkButton>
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

"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { Expert } from "@/app/api/__generated__/models/expert";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { PencilEdit02Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { SpendMeter } from "../../components/ExpertTeamCard/components/SpendMeter";
import {
  getThisWeekSpendLabel,
  getWeeklySpend,
  getWeeklySpendLabel,
} from "../../helpers";
import { EditBudgetDialog } from "./EditBudgetDialog/EditBudgetDialog";
import { ShortWindowMeter } from "./ShortWindowMeter";
import { useResetBudgetWindow } from "./useResetBudgetWindow";

interface Props {
  expert: Expert;
  /** The cover colour it sits on: text and meter take darker shades of it. */
  color?: string;
  className?: string;
}

export function ExpertBudgetSection({ expert, color, className }: Props) {
  const weeklySpend = getWeeklySpend(expert);
  const { offReason } = useOrgWork();
  const [isEditOpen, setIsEditOpen] = useState(false);
  const { reset: resetWeek, isPending: isResettingWeek } = useResetBudgetWindow(
    expert,
    "week",
  );

  return (
    <section
      aria-label={`${expert.name} budget`}
      style={
        color
          ? {
              // oxlint-disable-next-line design-system/no-inline-styles -- tinted by the expert's own colour, which is runtime data
              color: `color-mix(in srgb, ${color} 55%, rgb(var(--color-foreground-strong)))`,
            }
          : undefined
      }
      className={cn("flex w-full shrink-0 flex-col gap-1.5", className)}
    >
      <div className="flex items-center justify-between gap-2 tabular-nums">
        <div className="flex items-center gap-1">
          <Text
            variant="body"
            weight="medium"
            tone={color ? "inherit" : "secondary"}
          >
            Budget
          </Text>
          <Button
            type="button"
            variant="ghost"
            size="icon-xs"
            shape="sharp"
            leadingIcon={PencilEdit02Icon}
            aria-label="Edit budget"
            tone={color ? "inherit" : undefined}
            // oxlint-disable-next-line design-system/no-restyle -- the ghost Button has no variant with a tinted card's translucent hover
            className={cn(color && "hover:bg-surface/50")}
            onClick={() => setIsEditOpen(true)}
          />
        </div>
        <div className="flex items-center gap-1">
          <Text
            variant="body"
            weight="medium"
            tone={color ? "inherit" : "secondary"}
          >
            {getWeeklySpendLabel(expert)}
          </Text>
          {/* Enabled at $0 too: a weekly-budget pause can outlast its count,
              into a new week or past a reset whose resume failed, and this
              Reset is what lifts it. */}
          {weeklySpend ? (
            <WorkButton
              offReason={offReason}
              type="button"
              variant="ghost"
              size="small"
              aria-label="Reset weekly spend"
              tone={color ? "inherit" : undefined}
              loading={isResettingWeek}
              onClick={resetWeek}
            >
              Reset
            </WorkButton>
          ) : null}
        </div>
      </div>
      <SpendMeter
        spent={weeklySpend?.spent ?? 0}
        budget={weeklySpend?.budget ?? 1}
        muted={!weeklySpend}
        color={color}
      />
      <ShortWindowMeter expert={expert} window="fivehour" color={color} />
      <ShortWindowMeter expert={expert} window="day" color={color} />
      <EditBudgetDialog
        expert={expert}
        note={`This week: ${getThisWeekSpendLabel(expert)}`}
        open={isEditOpen}
        onClose={() => setIsEditOpen(false)}
      />
    </section>
  );
}

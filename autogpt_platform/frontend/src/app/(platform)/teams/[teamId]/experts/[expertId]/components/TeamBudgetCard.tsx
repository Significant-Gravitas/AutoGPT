import { PencilEdit02Icon } from "@hugeicons/core-free-icons";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { SpendMeter } from "@/app/(platform)/experts/components/ExpertTeamCard/components/SpendMeter";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { creditsToUsdLabel } from "@/lib/credits";
import { cn } from "@/lib/utils";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { isLimitReached, WEEKLY_BUDGET } from "../helpers";
import { useResetLimit } from "../useResetLimit";

interface Props {
  expert: TeamExpert;
  /** In credits; null is no limit. */
  weekly: number | null;
  /** In credits; null when it isn't known. */
  used: number | null;
  /** The cover's colour, which the text takes a darker shade of. */
  color?: string;
  canManage: boolean;
  onEdit: () => void;
}

/** The weekly budget, on the cover. */
export function TeamBudgetCard({
  expert,
  weekly,
  used,
  color,
  canManage,
  onEdit,
}: Props) {
  const { offReason } = useOrgWork(expert.organization_id);
  const { reset, isPending } = useResetLimit(expert);
  const tone = color ? "inherit" : undefined;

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
      className="order-last mt-4 flex w-full shrink-0 flex-col gap-1.5 rounded-xl bg-surface/75 px-3.5 py-2.5 shadow-sm ring-1 ring-foreground-base/5 backdrop-blur-md sm:relative sm:order-none sm:col-start-1 sm:row-start-1 sm:m-4 sm:w-auto sm:min-w-64 sm:self-start sm:justify-self-end"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1">
          <Text variant="body" weight="medium" tone="inherit">
            Budget
          </Text>
          {canManage ? (
            <Button
              variant="ghost"
              size="icon-xs"
              shape="sharp"
              leadingIcon={PencilEdit02Icon}
              aria-label="Edit budget"
              tone={tone}
              // oxlint-disable-next-line design-system/no-restyle -- the ghost Button has no variant with a tinted card's translucent hover
              className={cn(color && "hover:bg-surface/50")}
              onClick={onEdit}
            />
          ) : null}
        </div>
        <div className="flex shrink-0 items-center gap-3">
          <Text variant="body" weight="medium" tone="inherit" tabular>
            {describeBudget(weekly, used)}
          </Text>
          {canManage && weekly !== null ? (
            <WorkButton
              offReason={offReason}
              variant="link-quiet"
              size="inline"
              aria-label="Reset weekly spend"
              tone={tone}
              loading={isPending}
              onClick={() => reset("week", WEEKLY_BUDGET)}
            >
              Reset
            </WorkButton>
          ) : null}
        </div>
      </div>
      {weekly !== null && used !== null ? (
        <SpendMeter
          spent={used}
          budget={weekly}
          color={color}
          isReached={isLimitReached(used, weekly)}
        />
      ) : null}
    </section>
  );
}

function describeBudget(weekly: number | null, used: number | null) {
  if (weekly === null) return "No limit";
  return used === null
    ? `${creditsToUsdLabel(weekly)} a week`
    : `${creditsToUsdLabel(used)} / ${creditsToUsdLabel(weekly)}`;
}

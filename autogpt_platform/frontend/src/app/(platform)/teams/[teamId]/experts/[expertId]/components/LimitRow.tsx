import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { SpendMeter } from "@/app/(platform)/experts/components/ExpertTeamCard/components/SpendMeter";
import { Text } from "@/components/atoms/Text/Text";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import type { LimitShown } from "../helpers";
import { useResetLimit } from "../useResetLimit";

interface Props {
  expert: TeamExpert;
  limit: LimitShown;
  canReset: boolean;
}

export function LimitRow({ expert, limit, canReset }: Props) {
  const { name, value, meter, note, resets } = limit;
  const { offReason } = useOrgWork(expert.organization_id);
  const { reset, isPending } = useResetLimit(expert);

  return (
    <div className="flex flex-col gap-0.5 px-4 py-3">
      <dt className="flex items-baseline justify-between gap-3">
        <Text as="span" variant="body" weight="medium" tone="primary">
          {name}
        </Text>
        {canReset && resets ? (
          <WorkButton
            offReason={offReason}
            variant="link"
            size="inline"
            tone="secondary"
            aria-label={`Reset ${startInSentence(name)}`}
            loading={isPending}
            onClick={() => reset(resets, name)}
          >
            Reset
          </WorkButton>
        ) : null}
      </dt>
      <dd className="flex flex-col gap-2">
        <Text as="span" variant="small" tone="secondary" tabular>
          {value}
          {meter?.isReached ? (
            <Text as="span" variant="small" tone="warning">
              {" · Reached"}
            </Text>
          ) : null}
        </Text>
        {meter ? (
          <SpendMeter
            spent={meter.used}
            budget={meter.limit}
            span={{ label: name, period: meter.period }}
            isReached={meter.isReached}
          />
        ) : null}
        {note ? (
          <Text as="span" variant="small" tone="muted">
            {note}
          </Text>
        ) : null}
      </dd>
    </div>
  );
}

/** "weekly budget", "5-hour limit". */
function startInSentence(name: string) {
  return name.charAt(0).toLowerCase() + name.slice(1);
}

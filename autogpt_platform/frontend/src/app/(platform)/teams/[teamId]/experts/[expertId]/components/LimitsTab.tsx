import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { SpendMeter } from "@/app/(platform)/experts/components/ExpertTeamCard/components/SpendMeter";
import { Text } from "@/components/atoms/Text/Text";

import { describeLimits, describeSharedLimits } from "../helpers";
import { TabHeading } from "./TabHeading";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  /** Null when it isn't known. */
  used: TeamExpertLimitsUsed | null;
  /** When the page last asked for it, which "today" and "tomorrow" go by. */
  askedAt: number;
}

/** What the expert may spend. */
export function LimitsTab({ expert, team, used, askedAt }: Props) {
  return (
    <section aria-label="Limits" className="flex max-w-[46rem] flex-col gap-2">
      <TabHeading title="Limits" line={`What ${expert.name} may spend`} />
      {expert.budgets ? (
        <>
          <dl className="divide-y divide-separator rounded-2xl bg-surface smooth-shadow-ring-sm">
            {describeLimits(expert.budgets, used, askedAt).map(
              ({ name, value, meter, note }) => (
                <div key={name} className="flex flex-col gap-0.5 px-4 py-3">
                  <Text as="dt" variant="body" weight="medium" tone="primary">
                    {name}
                  </Text>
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
              ),
            )}
          </dl>
          <Text variant="small" tone="muted" className="mx-1.5 mt-1">
            {describeSharedLimits(team.name, team.member_count)}
          </Text>
        </>
      ) : (
        // Everyone in the team is sent them, also where all are empty.
        <Text variant="body" tone="secondary">
          Couldn&apos;t load {expert.name}&apos;s limits.
        </Text>
      )}
    </section>
  );
}

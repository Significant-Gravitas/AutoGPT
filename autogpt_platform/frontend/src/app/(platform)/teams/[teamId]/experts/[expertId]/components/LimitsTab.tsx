import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Text } from "@/components/atoms/Text/Text";

import { describeLimits, describeSharedLimits } from "../helpers";
import { TabHeading } from "./TabHeading";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
}

/** What the expert may spend. */
export function LimitsTab({ expert, team }: Props) {
  return (
    <section aria-label="Limits" className="flex max-w-[46rem] flex-col gap-2">
      <TabHeading title="Limits" line={`What ${expert.name} may spend`} />
      {expert.budgets ? (
        <>
          <dl className="divide-y divide-separator rounded-2xl bg-surface smooth-shadow-ring-sm">
            {describeLimits(expert.budgets).map(({ name, value }) => (
              <div key={name} className="flex flex-col gap-0.5 px-4 py-3">
                <Text as="dt" variant="body" weight="medium" tone="primary">
                  {name}
                </Text>
                <Text as="dd" variant="small" tone="secondary" tabular>
                  {value}
                </Text>
              </div>
            ))}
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

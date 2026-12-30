import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Text } from "@/components/atoms/Text/Text";

import { describeLimits, describeSharedLimits } from "../helpers";
import { TabHeading } from "./TabHeading";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
}

/** What the expert may spend. How much is used isn't known yet. */
export function LimitsTab({ expert, team }: Props) {
  if (!expert.budgets) return null;
  return (
    <section aria-label="Limits" className="flex max-w-[46rem] flex-col gap-2">
      <TabHeading title="Limits" line={`What ${expert.name} may spend`} />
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
    </section>
  );
}

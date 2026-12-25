import { Text } from "@/components/atoms/Text/Text";

import type { getTotals } from "../../helpers";

interface Props {
  totals: ReturnType<typeof getTotals>;
}

export function AllTeamsTotals({ totals }: Props) {
  const stats = [
    { label: "Teams", value: totals.teams },
    { label: "Members", value: totals.members },
    { label: "Workflows", value: totals.workflows },
    { label: "Private teams", value: totals.privateTeams },
  ];
  return (
    <dl className="grid grid-cols-2 gap-3 md:grid-cols-4">
      {stats.map((stat) => (
        <div
          key={stat.label}
          className="flex items-baseline gap-2 rounded-lg border border-separator bg-surface px-4 py-3"
        >
          <dt className="order-last">
            <Text as="span" variant="small" tone="secondary">
              {stat.label}
            </Text>
          </dt>
          <dd>
            <Text as="span" variant="h4" tabular>
              {stat.value}
            </Text>
          </dd>
        </div>
      ))}
    </dl>
  );
}

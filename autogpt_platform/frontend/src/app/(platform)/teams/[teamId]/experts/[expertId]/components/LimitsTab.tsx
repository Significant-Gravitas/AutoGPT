import { PencilEdit02Icon } from "@hugeicons/core-free-icons";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { describeLimits, describeSharedLimits } from "../helpers";
import { LimitRow } from "./LimitRow";
import { TabHeading } from "./TabHeading";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  /** Null when it isn't known. */
  used: TeamExpertLimitsUsed | null;
  /** When the page last asked for it, which "today" and "tomorrow" go by. */
  askedAt: number;
  canManage: boolean;
  onChange: () => void;
}

/** What the expert may spend. */
export function LimitsTab({
  expert,
  team,
  used,
  askedAt,
  canManage,
  onChange,
}: Props) {
  return (
    <section aria-label="Limits" className="flex max-w-[46rem] flex-col gap-2">
      <TabHeading
        title="Limits"
        line={`What ${expert.name} may spend`}
        action={
          canManage && expert.budgets ? (
            <Button
              variant="secondary"
              size="small"
              leadingIcon={PencilEdit02Icon}
              className="max-sm:min-w-0"
              onClick={onChange}
            >
              <span className="max-sm:sr-only">Change limits</span>
            </Button>
          ) : null
        }
      />
      {expert.budgets ? (
        <>
          <dl className="divide-y divide-separator rounded-2xl bg-surface smooth-shadow-ring-sm">
            {describeLimits(expert.budgets, used, askedAt).map((limit) => (
              <LimitRow
                key={limit.name}
                expert={expert}
                limit={limit}
                canReset={canManage}
              />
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

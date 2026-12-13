"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { SpendTable } from "./components/SpendTable/SpendTable";
import {
  chargeCount,
  emptySpendMessage,
  formatSpend,
  spendDescription,
} from "./helpers";
import { useTeamSpendSection } from "./useTeamSpendSection";

interface Props {
  orgId: string;
}

// A team organization's spend. The server answers each member with what their
// role covers: their own spend, their teams' too, or every team's and person's.
// Team names come from the answer, not TeamBadge, since the owner, admins and
// billing managers see teams they aren't in.
export function TeamSpendSection({ orgId }: Props) {
  const { spend, isLoading, isError, refetch } = useTeamSpendSection(orgId);

  return (
    <section
      className="flex flex-col gap-4"
      data-testid="org-team-spend-section"
    >
      <div className="flex flex-col gap-1">
        <Text variant="h4" as="h2">
          Spend
        </Text>
        {spend ? (
          <Text variant="body" tone="muted">
            {spendDescription(spend.view)}
          </Text>
        ) : null}
      </div>

      {isLoading ? (
        <Skeleton className="h-40 w-full" />
      ) : isError || !spend ? (
        <ErrorCard
          responseError={{ message: "Failed to load spend" }}
          context="spend"
          onRetry={() => refetch()}
        />
      ) : spend.teams.length === 0 ? (
        <Text variant="small" tone="muted" data-testid="org-spend-empty">
          {emptySpendMessage(spend.view)}
        </Text>
      ) : (
        <>
          <Text variant="body" weight="medium" data-testid="org-spend-total">
            {formatSpend(spend.total_spent)} across{" "}
            {chargeCount(spend.transaction_count)}
          </Text>
          <SpendTable spend={spend} />
        </>
      )}
    </section>
  );
}

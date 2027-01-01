"use client";

import { AlertCircleIcon } from "@hugeicons/core-free-icons";
import { Fragment } from "react";
import { PlanNote } from "@/app/(platform)/components/PlanLine/PlanNote";
import type { HomeDashboardResponse } from "@/app/api/__generated__/models/homeDashboardResponse";
import { Text } from "@/components/atoms/Text/Text";
import { waitsUntil } from "@/services/org-team/plan-status";
import { HomeTileFilter } from "../HomeTileFilter/HomeTileFilter";
import { HomeTile } from "../HomeTile/HomeTile";
import { AttentionRow } from "./components/AttentionRow";
import { HeldCall } from "./components/HeldCall";
import { HeldReviewDialog } from "./components/HeldReviewDialog";
import { isHeldCall } from "./helpers";
import type { AttentionListRow } from "./useHeldReview";
import { useNeedsYou } from "./useNeedsYou";

interface Props {
  dashboard: HomeDashboardResponse;
  className?: string;
}

export function NeedsYou({ dashboard, className }: Props) {
  const {
    working,
    waiting,
    pendingCount,
    filterOptions,
    hasFilters,
    selectedKind,
    selectKind,
    pendingIDs,
    decide,
    held,
    carousel,
  } = useNeedsYou({ items: dashboard.attention });

  function renderRow(
    { item, receipt }: AttentionListRow,
    offReason: string | null,
  ) {
    return isHeldCall(item) ? (
      <HeldCall
        key={item.id}
        item={item}
        receipt={receipt}
        status={held.statusOf(item.id)}
        failed={held.hasFailed(item.id)}
        offReason={offReason}
        onOpen={() => carousel.openAt(item.id)}
        onDecide={(approved) => held.decide([item], approved)}
      />
    ) : (
      <AttentionRow
        key={item.id}
        item={item}
        isProcessing={pendingIDs.has(item.id)}
        offReason={offReason}
        onDecision={decide}
      />
    );
  }

  return (
    <HomeTile
      className={className}
      icon={AlertCircleIcon}
      title="Needs you"
      badge={
        <span className="rounded-md bg-surface-hover px-1.5 py-0.5">
          <Text
            variant="small"
            weight="medium"
            as="span"
            role="status"
            aria-label={`${pendingCount} ${pendingCount === 1 ? "item needs" : "items need"} your attention`}
            tone="secondary"
            tabular
            className="block"
          >
            {pendingCount}
          </Text>
        </span>
      }
      meta={
        hasFilters ? (
          <HomeTileFilter
            ariaLabelPrefix="Filter interventions"
            value={selectedKind}
            options={filterOptions}
            onChange={(value) => selectKind(value as typeof selectedKind)}
          />
        ) : null
      }
    >
      <div className="divide-y divide-separator">
        {working.map((row) => renderRow(row, null))}
        {waiting.map(({ organizationID, plan, orgName, offReason, rows }) => (
          <Fragment key={organizationID}>
            <PlanNote className="px-4 py-2">
              {waitsUntil(plan, orgName, rows.length)}
            </PlanNote>
            {rows.map((row) => renderRow(row, offReason))}
          </Fragment>
        ))}
      </div>
      <span className="sr-only" aria-live="polite">
        {held.announcement}
      </span>
      <HeldReviewDialog carousel={carousel} held={held} />
    </HomeTile>
  );
}

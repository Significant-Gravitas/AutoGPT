"use client";

import { Fragment } from "react";
import { PlanNote } from "@/app/(platform)/components/PlanLine/PlanNote";
import { HeldCall } from "@/app/(platform)/home/components/NeedsYou/components/HeldCall";
import { HeldReviewDialog } from "@/app/(platform)/home/components/NeedsYou/components/HeldReviewDialog";
import { isHeldCall } from "@/app/(platform)/home/components/NeedsYou/helpers";
import type { AttentionListRow } from "@/app/(platform)/home/components/NeedsYou/useHeldReview";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { waitsUntil } from "@/services/org-team/plan-status";
import { ExpertAttentionCard } from "./ExpertAttentionCard";
import { useExpertNeedsYou } from "./useExpertNeedsYou";

interface Props {
  expert: Expert;
}

/** One card per item, styled like the stack sections in the chat sidebar.
 *  A held AutoPilot call is the same row and detail Home shows. */
export function ExpertNeedsYouSection({ expert }: Props) {
  const {
    working,
    waiting,
    isEmpty,
    pendingCount,
    pendingIDs,
    decide,
    held,
    carousel,
  } = useExpertNeedsYou({ expertId: expert.id });

  if (isEmpty) return null;

  function renderRow(
    { item, receipt }: AttentionListRow,
    offReason: string | null,
  ) {
    return isHeldCall(item) ? (
      <div
        key={item.id}
        className="overflow-hidden rounded-2xl bg-surface smooth-shadow-ring-sm"
      >
        <HeldCall
          item={item}
          receipt={receipt}
          status={held.statusOf(item.id)}
          failed={held.hasFailed(item.id)}
          avatarSize={32}
          offReason={offReason}
          onOpen={() => carousel.openAt(item.id)}
          onDecide={(approved) => held.decide([item], approved)}
        />
      </div>
    ) : (
      <ExpertAttentionCard
        key={item.id}
        item={item}
        isProcessing={pendingIDs.has(item.id)}
        offReason={offReason}
        onDecision={decide}
      />
    );
  }

  return (
    <section aria-label="Needs you" className="flex min-w-0 flex-col">
      {/* No visible heading: the cards say what needs doing. The count is
          still announced for screen readers. */}
      <span role="status" className="sr-only">
        {`${pendingCount} ${pendingCount === 1 ? "item needs" : "items need"} your attention`}
      </span>
      <div className="flex flex-col gap-2">
        {working.map((row) => renderRow(row, null))}
        {waiting.map(({ organizationID, plan, orgName, offReason, rows }) => (
          <Fragment key={organizationID}>
            <PlanNote className="px-3.5 pt-1">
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
    </section>
  );
}

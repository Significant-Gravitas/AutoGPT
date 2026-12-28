"use client";

import type { HomeExpert } from "@/app/api/__generated__/models/homeExpert";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { HeldReviewDialog } from "@/app/(platform)/home/components/NeedsYou/components/HeldReviewDialog";
import { cn } from "@/lib/utils";
import { ApprovalCard } from "./components/ApprovalCard/ApprovalCard";
import { CompactApprovalLine } from "./components/CompactApprovalLine";
import { QueueFooter } from "./components/QueueFooter";
import { QueueHeader } from "./components/QueueHeader";
import { ReceiptLine } from "./components/ReceiptLine";
import {
  type ApprovalItem,
  approvalCardId,
  approveAllLabel,
  canApproveAll,
  isBare,
  modeLine,
} from "./helpers";
import { useApprovalQueue } from "./useApprovalQueue";
import { useChatReview } from "./useChatReview";
import { approveManyLabel, queueWords, rejectManyLabels } from "./actionWords";

interface Props {
  // Oldest first, as the gate raised them.
  items: ApprovalItem[];
  // The same cards as rows, which the review dialog reads; none, no dialog.
  reviews?: PendingHumanReviewModel[];
  // Cards answered before this mount whose calls have not run yet.
  answered?: PendingHumanReviewModel[];
  // The chat's Expert, or null in a chat with Otto.
  expertName?: string | null;
  expert?: HomeExpert | null;
  onAnswered: (turnFollows: boolean) => void;
  onContinued?: () => void;
  // Inside a task card: the region's own name, who asks, and buttons that
  // name the action. Without it the queue reads as the chat's own.
  forTask?: { label: string; asker: string } | null;
  // Cards that moved into a task card: gone from here, not answered.
  movedAway?: ReadonlySet<string>;
  // The chat's task list is on its way, so no card counts as gone yet.
  waiting?: boolean;
}

// From this many cards up, each collapses to one line.
export const COMPACT_FROM = 4;

export function ApprovalQueue({
  items,
  reviews = [],
  answered,
  expertName = null,
  expert = null,
  onAnswered,
  onContinued,
  forTask = null,
  movedAway,
  waiting = false,
}: Props) {
  const queue = useApprovalQueue({
    items,
    answered,
    movedAway,
    waiting,
    onAnswered,
    onContinued,
  });
  const review = useChatReview({ queue, reviews, expert });
  const { pending, receipts, leaving } = queue;
  const dialogOpen = review.carousel.open;
  if (pending.length === 0 && receipts.length === 0 && !dialogOpen) return null;

  const compact = pending.length >= COMPACT_FROM;
  const mode = pending.find((item) => item.mode)?.mode ?? null;
  const showModeLine = pending.some((item) => item.reasonKind === "mode");
  const approvable = canApproveAll(pending, compact) ? pending : null;
  const anyBusy = pending.some(
    (item) => queue.statusOf(item.reviewId) !== "idle",
  );
  const { label, asker, verbOf, allVerb } = queueWords(forTask, pending);

  const dialog = (
    <HeldReviewDialog
      carousel={review.carousel}
      held={review.held}
      chatLink={false}
    />
  );

  if (queue.collapsed)
    return (
      <section
        aria-label={label}
        className="overflow-hidden rounded-xl border border-border-base bg-surface"
      >
        <QueueHeader
          count={pending.length}
          mode={mode}
          approveAll={null}
          onReviewAll={null}
          onShow={queue.expand}
        />
        {dialog}
      </section>
    );

  return (
    <section
      aria-label={label}
      className={cn(
        "overflow-hidden rounded-xl border border-border-base bg-surface transition-opacity duration-200 motion-reduce:transition-none",
        leaving && "opacity-0",
      )}
    >
      <QueueHeader
        count={pending.length}
        mode={mode}
        approveAll={
          approvable
            ? {
                label:
                  allVerb && !approvable[0].approveCoversChat
                    ? approveManyLabel(approvable.length, allVerb)
                    : approveAllLabel(approvable),
                busy: anyBusy,
                onClick: () => queue.answer(approvable, true),
              }
            : null
        }
        onReviewAll={
          reviews.length > 0 && pending.length >= 2 ? review.open : null
        }
        onShow={null}
      />
      {showModeLine && pending.length > 0 && (
        <p className="border-b border-separator px-4 py-2 text-body text-foreground-tertiary">
          {modeLine(mode, asker)}
        </p>
      )}
      <ol className="divide-y divide-separator">
        {pending.map((item) => (
          <li
            key={item.reviewId}
            id={approvalCardId(item.reviewId)}
            tabIndex={-1}
            className="scroll-mb-24 outline-none focus-visible:ring-2 focus-visible:ring-border-strong focus-visible:ring-inset"
          >
            {compact &&
            queue.openId !== item.reviewId &&
            !queue.hasFailed(item.reviewId) ? (
              <CompactApprovalLine
                item={item}
                bare={isBare(item)}
                status={queue.statusOf(item.reviewId)}
                verb={verbOf(item)}
                stacked={Boolean(forTask)}
                onOpen={() => queue.setOpenId(item.reviewId)}
                onApprove={() => queue.answer([item], true)}
                onReject={() => queue.answer([item], false)}
              />
            ) : (
              <ApprovalCard
                item={item}
                status={queue.statusOf(item.reviewId)}
                failed={queue.hasFailed(item.reviewId)}
                expertName={expertName}
                verb={verbOf(item)}
                headingLevel={forTask ? "h4" : "h3"}
                onApprove={(rule, scope) =>
                  queue.answer([item], true, rule, scope)
                }
                onReject={() => queue.answer([item], false)}
              />
            )}
          </li>
        ))}
      </ol>
      <ul aria-live="polite" className="divide-y divide-separator">
        {receipts.map((receipt) => (
          <ReceiptLine key={receipt.item.reviewId} receipt={receipt} />
        ))}
      </ul>
      {(pending.length >= 2 || queue.canContinue) && (
        <QueueFooter
          rejectAll={
            pending.length >= 2
              ? {
                  count: pending.length,
                  ...rejectManyLabels(pending.length, allVerb),
                  asker,
                  confirming: queue.confirmRejectAll,
                  onAsk: () => queue.setConfirmRejectAll(true),
                  onCancel: () => queue.setConfirmRejectAll(false),
                  onConfirm: () => queue.answer(pending, false),
                }
              : null
          }
          onContinue={queue.canContinue ? queue.continueNow : null}
          busy={anyBusy || queue.isContinuing}
        />
      )}
      {dialog}
    </section>
  );
}

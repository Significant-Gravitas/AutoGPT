import { getGetHomeFeedQueryKey } from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { AttentionRow } from "../../../NeedsYou/components/AttentionRow";
import { HeldCall } from "../../../NeedsYou/components/HeldCall";
import { HeldReviewDialog } from "../../../NeedsYou/components/HeldReviewDialog";
import { isHeldCall } from "../../../NeedsYou/helpers";
import { useNeedsYou } from "../../../NeedsYou/useNeedsYou";

interface Props {
  items: HomeAttentionItem[];
}

/** What else needs the customer that no card asks (a workflow's approval,
 *  a paused Expert, credits), as the old Home's rows, in one card under
 *  Needs you's decision; the section's heading counts them. A decision
 *  here reads the Home feed again, so the row it answered goes. Each
 *  row's approve is secondary, so it never adds a second primary button
 *  to Home. */
export function FeedAttention({ items }: Props) {
  const refreshKey = getGetHomeFeedQueryKey();
  const { visibleRows, pendingIDs, decide, held, carousel } = useNeedsYou({
    items,
    refreshKey,
  });
  if (!visibleRows.length) return null;

  return (
    <div className="overflow-hidden rounded-3xl bg-surface smooth-shadow-ring-sm">
      <div className="divide-y divide-separator">
        {visibleRows.map(({ item, receipt }) =>
          isHeldCall(item) ? (
            <HeldCall
              key={item.id}
              item={item}
              receipt={receipt}
              status={held.statusOf(item.id)}
              failed={held.hasFailed(item.id)}
              onOpen={() => carousel.openAt(item.id)}
              onDecide={(approved) => held.decide([item], approved)}
              approveVariant="secondary"
            />
          ) : (
            <AttentionRow
              key={item.id}
              item={item}
              isProcessing={pendingIDs.has(item.id)}
              onDecision={decide}
              approveVariant="secondary"
              refreshKey={refreshKey}
            />
          ),
        )}
      </div>
      <span className="sr-only" aria-live="polite">
        {held.announcement}
      </span>
      <HeldReviewDialog carousel={carousel} held={held} />
    </div>
  );
}

import { useId } from "react";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { Text } from "@/components/atoms/Text/Text";
import { AttentionRow } from "../../NeedsYou/components/AttentionRow";
import { HeldCall } from "../../NeedsYou/components/HeldCall";
import { HeldReviewDialog } from "../../NeedsYou/components/HeldReviewDialog";
import { isHeldCall } from "../../NeedsYou/helpers";
import { useNeedsYou } from "../../NeedsYou/useNeedsYou";

interface Props {
  items: HomeAttentionItem[];
}

/** What else needs the customer that no card asks (a workflow's approval,
 *  a paused Expert, credits), as the old Home's rows, under the card. */
export function FeedAttention({ items }: Props) {
  const headingId = useId();
  const { visibleRows, pendingCount, pendingIDs, decide, held, carousel } =
    useNeedsYou({ items });
  if (!visibleRows.length) return null;

  return (
    <section
      aria-labelledby={headingId}
      className="mb-4 overflow-hidden rounded-3xl bg-surface smooth-shadow-ring-sm"
    >
      <div className="flex items-baseline gap-2.5 border-b border-separator px-5 py-3">
        <Text id={headingId} as="h2" variant="h5" tone="primary">
          Also needs you
        </Text>
        <Text as="span" variant="body-sm" tone="muted" tabular>
          {pendingCount}
        </Text>
      </div>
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
            />
          ) : (
            <AttentionRow
              key={item.id}
              item={item}
              isProcessing={pendingIDs.has(item.id)}
              onDecision={decide}
            />
          ),
        )}
      </div>
      <span className="sr-only" aria-live="polite">
        {held.announcement}
      </span>
      <HeldReviewDialog carousel={carousel} held={held} />
    </section>
  );
}

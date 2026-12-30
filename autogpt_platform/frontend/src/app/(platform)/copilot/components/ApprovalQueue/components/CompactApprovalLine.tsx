import { Button } from "@/components/atoms/Button/Button";
import { cn } from "@/lib/utils";
import { approveOneLabel, rejectOneLabel } from "../actionWords";
import { type ApprovalItem, approveLabel } from "../helpers";
import type { CardStatus } from "./ApprovalCard/ApprovalCard";
import { ApprovalHeadline } from "./ApprovalHeadline";

interface Props {
  item: ApprovalItem;
  // Nothing beyond the headline to show, so it can be answered in place.
  bare: boolean;
  status: CardStatus;
  // The action its buttons name; null says Approve and Reject.
  verb?: string | null;
  // Where the row is narrow, the buttons go under the headline, so a long
  // headline is not cut to a letter (a task card's longer button words).
  stacked?: boolean;
  onOpen: () => void;
  onApprove: () => void;
  onReject: () => void;
}

export function CompactApprovalLine({
  item,
  bare,
  status,
  verb = null,
  stacked = false,
  onOpen,
  onApprove,
  onReject,
}: Props) {
  const busy = status !== "idle";
  const line = (
    <div
      className={cn(
        "flex gap-3 px-4 py-2",
        stacked
          ? "flex-col items-stretch gap-2 @min-[30rem]:flex-row @min-[30rem]:items-center @min-[30rem]:gap-3"
          : "items-center",
      )}
    >
      <button
        type="button"
        onClick={onOpen}
        className="min-w-0 flex-1 rounded-md text-left hover:opacity-80 focus-visible:ring-2 focus-visible:ring-border-strong focus-visible:outline-none"
      >
        <ApprovalHeadline item={item} compact />
      </button>
      {bare ? (
        <div
          className={cn(
            "flex shrink-0 gap-2",
            stacked &&
              "flex-wrap pl-9 @min-[30rem]:flex-nowrap @min-[30rem]:pl-0",
          )}
        >
          <Button
            size="xs"
            variant="primary"
            shape="pill"
            loading={status === "approving"}
            disabled={busy}
            onClick={onApprove}
          >
            {verb && !item.approveCoversChat
              ? approveOneLabel(verb)
              : approveLabel(item)}
          </Button>
          <Button
            size="xs"
            variant="secondary"
            shape="pill"
            loading={status === "rejecting"}
            disabled={busy}
            onClick={onReject}
          >
            {rejectOneLabel(verb)}
          </Button>
        </div>
      ) : (
        <Button
          size="xs"
          variant="secondary"
          shape="pill"
          className={cn(
            "shrink-0",
            stacked && "self-start @min-[30rem]:self-auto",
          )}
          onClick={onOpen}
        >
          Review
        </Button>
      )}
    </div>
  );
  return stacked ? <div className="@container">{line}</div> : line;
}

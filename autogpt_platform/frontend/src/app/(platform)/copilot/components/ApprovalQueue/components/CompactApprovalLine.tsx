import { Button } from "@/components/atoms/Button/Button";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Text } from "@/components/atoms/Text/Text";
import type { ApprovalItem } from "../helpers";
import { summaryLine } from "../plainWords";
import type { CardStatus } from "./ApprovalCard/ApprovalCard";
import { ApprovalHeadline } from "./ApprovalHeadline";

interface Props {
  item: ApprovalItem;
  // Nothing beyond the headline to show, so it can be answered in place.
  bare: boolean;
  status: CardStatus;
  // Why it can't be answered now; both answers are then off.
  offReason: string | null;
  onOpen: () => void;
  onApprove: () => void;
  onReject: () => void;
}

export function CompactApprovalLine({
  item,
  bare,
  status,
  offReason,
  onOpen,
  onApprove,
  onReject,
}: Props) {
  const busy = status !== "idle";
  return (
    <div className="flex items-center gap-3 px-4 py-2">
      <button
        type="button"
        onClick={onOpen}
        className="min-w-0 flex-1 rounded-md text-left hover:opacity-80 focus-visible:ring-2 focus-visible:ring-border-strong focus-visible:outline-none"
      >
        <ApprovalHeadline item={item} compact />
        {item.plainWords && (
          <Text
            variant="body"
            as="span"
            tone="muted"
            className="ml-[38px] line-clamp-3 break-words"
          >
            {summaryLine(item.plainWords)}
          </Text>
        )}
      </button>
      {bare ? (
        <div className="flex shrink-0 gap-2">
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              size="xs"
              variant="primary"
              shape="pill"
              loading={status === "approving"}
              disabled={busy || offReason !== null}
              onClick={onApprove}
            >
              Approve
            </Button>
          </ReadOnlyReasonTooltip>
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              size="xs"
              variant="secondary"
              shape="pill"
              loading={status === "rejecting"}
              disabled={busy || offReason !== null}
              onClick={onReject}
            >
              Reject
            </Button>
          </ReadOnlyReasonTooltip>
        </div>
      ) : (
        <Button
          size="xs"
          variant="secondary"
          shape="pill"
          className="shrink-0"
          onClick={onOpen}
        >
          Review
        </Button>
      )}
    </div>
  );
}

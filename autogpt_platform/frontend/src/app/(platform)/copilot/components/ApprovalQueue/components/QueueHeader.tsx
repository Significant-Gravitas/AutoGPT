import { Button } from "@/components/atoms/Button/Button";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { modeLabel } from "../helpers";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  count: number;
  mode: string | null;
  approveAll: {
    label: string;
    busy: boolean;
    // Why nothing can be answered now; it is then off.
    offReason: string | null;
    onClick: () => void;
  } | null;
  onReviewAll: (() => void) | null;
  // Collapsed after Close and continue: the header alone, and a way back.
  onShow: (() => void) | null;
}

export function QueueHeader({
  count,
  mode,
  approveAll,
  onReviewAll,
  onShow,
}: Props) {
  return (
    <div className="flex min-h-11 flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-separator bg-surface-muted/60 px-4 py-2">
      <span className="flex items-baseline gap-2 text-body font-medium text-foreground-strong">
        Waiting for you
        <span className="text-foreground-tertiary tabular-nums">{count}</span>
      </span>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        {modeLabel(mode) && (
          <Text variant="small" leading="4" as="span" tone="muted">
            {modeLabel(mode)}
          </Text>
        )}
        {onShow ? (
          <Button
            type="button"
            size="small"
            variant="secondary"
            className="min-w-0"
            aria-label="Show waiting cards"
            aria-expanded={false}
            // Close and continue removed the button that had focus.
            autoFocus
            onClick={onShow}
          >
            Show
          </Button>
        ) : (
          <>
            {onReviewAll && (
              <Button
                type="button"
                size="small"
                variant="secondary"
                className="min-w-0"
                onClick={onReviewAll}
              >
                Review all
              </Button>
            )}
            {approveAll && (
              <ReadOnlyReasonTooltip reason={approveAll.offReason}>
                <Button
                  size="small"
                  variant="secondary"
                  className="min-w-0"
                  disabled={approveAll.busy || approveAll.offReason !== null}
                  onClick={approveAll.onClick}
                >
                  {approveAll.label}
                </Button>
              </ReadOnlyReasonTooltip>
            )}
          </>
        )}
      </div>
    </div>
  );
}

import { Button } from "@/components/atoms/Button/Button";
import { PlanNote } from "@/app/(platform)/components/PlanLine/PlanNote";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";

interface Props {
  rejectAll: {
    count: number;
    confirming: boolean;
    onAsk: () => void;
    onCancel: () => void;
    onConfirm: () => void;
  } | null;
  // Shown once something is answered and something still waits.
  onContinue: (() => void) | null;
  busy: boolean;
  // Why nothing can be answered now; everything here is then off.
  offReason: string | null;
  planNote: string | null;
}

export function QueueFooter({
  rejectAll,
  onContinue,
  busy,
  offReason,
  planNote,
}: Props) {
  const isOff = busy || offReason !== null;
  const isConfirming = rejectAll?.confirming && !offReason;
  return (
    <div className="flex flex-wrap items-center gap-2 border-t border-separator bg-surface-muted/60 px-4 py-2 text-body">
      {rejectAll && isConfirming ? (
        <>
          <span role="alert" className="text-foreground-body">
            Reject all {rejectAll.count}? {AUTOPILOT_NAME} will be told none of
            them ran.
          </span>
          <Button
            size="xs"
            variant="primary"
            shape="pill"
            disabled={busy}
            onClick={rejectAll.onConfirm}
          >
            Reject all
          </Button>
          <Button
            size="xs"
            variant="ghost"
            shape="pill"
            onClick={rejectAll.onCancel}
          >
            Cancel
          </Button>
        </>
      ) : rejectAll ? (
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="link"
            size="inline"
            disabled={isOff}
            onClick={rejectAll.onAsk}
          >
            Reject all {rejectAll.count}…
          </Button>
        </ReadOnlyReasonTooltip>
      ) : null}
      {onContinue && !isConfirming && (
        <div className="ml-auto">
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              type="button"
              size="small"
              variant="secondary"
              className="min-w-0"
              disabled={isOff}
              onClick={onContinue}
            >
              Close and continue
            </Button>
          </ReadOnlyReasonTooltip>
        </div>
      )}
      {planNote ? <PlanNote className="basis-full">{planNote}</PlanNote> : null}
    </div>
  );
}

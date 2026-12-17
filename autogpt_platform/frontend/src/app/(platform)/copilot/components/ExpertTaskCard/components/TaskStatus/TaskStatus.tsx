import {
  statusText,
  type ExpertTaskCancelReason,
  type ExpertTaskMove,
  type ExpertTaskStatus,
} from "../../helpers";
import { CancelledNotice } from "../CancelledNotice/CancelledNotice";
import { ScheduledNotice } from "../ScheduledNotice/ScheduledNotice";
import { StuckNotice } from "../StuckNotice/StuckNotice";

interface Props {
  status: ExpertTaskStatus;
  expertName: string;
  cancelReason?: ExpertTaskCancelReason;
  stuckReason?: string | null;
  onRetry?: () => void;
  isRetrying?: boolean;
  /** Inside another chat's pointer card: no "answers here" note. */
  elsewhere?: boolean;
  /** When a scheduled task runs next. */
  nextRun?: string | null;
  movedTo?: ExpertTaskMove | null;
  onTrack?: () => void;
  isTracking?: boolean;
}

/** What a screen reader hears of the status, and hears again when it
 *  changes, then Scheduled, Stuck and Cancelled in their own words. The
 *  header's mark shows the status itself. The spoken line takes no room,
 *  so a card with no notice keeps its spacing. */
export function TaskStatus({
  status,
  expertName,
  cancelReason = "cancelled",
  stuckReason,
  onRetry,
  isRetrying,
  elsewhere = false,
  nextRun,
  movedTo,
  onTrack,
  isTracking,
}: Props) {
  return (
    <>
      <p className="sr-only" aria-live="polite">
        {statusText(status, cancelReason, movedTo)}
      </p>
      {status === "scheduled" ? <ScheduledNotice nextRun={nextRun} /> : null}
      {status === "stuck" ? (
        <StuckNotice
          reason={stuckReason}
          expertName={expertName}
          onRetry={onRetry}
          isRetrying={isRetrying}
        />
      ) : null}
      {status === "cancelled" ? (
        <CancelledNotice
          reason={cancelReason}
          expertName={expertName}
          elsewhere={elsewhere}
          movedTo={movedTo}
          onTrack={onTrack}
          isTracking={isTracking}
        />
      ) : null}
    </>
  );
}

import {
  statusText,
  trackIndex,
  type ExpertTaskCancelReason,
  type ExpertTaskMove,
  type ExpertTaskStatus,
} from "../../helpers";
import { CancelledNotice } from "../CancelledNotice/CancelledNotice";
import { ScheduledNotice } from "../ScheduledNotice/ScheduledNotice";
import { StatusTrack } from "../StatusTrack/StatusTrack";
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

/** The track for Asked to Done, or Scheduled, Stuck and Cancelled in their
 *  own words. A screen reader hears one line, and hears it again when it
 *  changes. */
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
    <div className="flex flex-col gap-3">
      <p className="sr-only" aria-live="polite">
        {statusText(status, cancelReason, movedTo)}
      </p>
      {trackIndex(status) !== null ? <StatusTrack status={status} /> : null}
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
    </div>
  );
}

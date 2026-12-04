import {
  statusText,
  trackIndex,
  type ExpertTaskCancelReason,
  type ExpertTaskStatus,
} from "../../helpers";
import { CancelledNotice } from "../CancelledNotice/CancelledNotice";
import { StatusTrack } from "../StatusTrack/StatusTrack";
import { StuckNotice } from "../StuckNotice/StuckNotice";

interface Props {
  status: ExpertTaskStatus;
  expertName: string;
  cancelReason?: ExpertTaskCancelReason;
  stuckReason?: string | null;
  isRetrying?: boolean;
  onRetry?: () => void;
  /** Inside another chat's pointer card: no "answers here" note. */
  elsewhere?: boolean;
}

/** The track for Asked to Done, or Stuck and Cancelled in their own words.
 *  A screen reader hears one line, and hears it again when it changes. */
export function TaskStatus({
  status,
  expertName,
  cancelReason = "cancelled",
  stuckReason,
  isRetrying,
  onRetry,
  elsewhere = false,
}: Props) {
  return (
    <div className="flex flex-col gap-3">
      <p className="sr-only" aria-live="polite">
        {statusText(status, cancelReason)}
      </p>
      {trackIndex(status) !== null ? <StatusTrack status={status} /> : null}
      {status === "stuck" ? (
        <StuckNotice
          reason={stuckReason}
          isRetrying={isRetrying}
          onRetry={onRetry}
        />
      ) : null}
      {status === "cancelled" ? (
        <CancelledNotice
          reason={cancelReason}
          expertName={expertName}
          withNote={!elsewhere}
        />
      ) : null}
    </div>
  );
}

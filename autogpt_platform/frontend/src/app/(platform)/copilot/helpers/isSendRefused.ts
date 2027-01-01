import { ApiError } from "@/lib/api-error";
import { SentNowError } from "../components/SendAtReset/helpers";
import { CopilotAuthError } from "../helpers";
import { SendInFlightError } from "../stream/turnRuntime";
import { QueueFollowUpFullError } from "./queueFollowUpMessage";
import { ReportedSendError } from "./reportedSendError";
import { SessionStartingError } from "./sessionStartingError";

// The server may have taken a request it answered with one of these.
const UNCLEAR_STATUSES = new Set([408, 425, 429]);

/** Whether a failed send surely went nowhere, so sending it again can't start
 *  a second turn. A request that failed in transit may have started one. */
export function isSendRefused(error: unknown): boolean {
  if (error instanceof SentNowError) return isSendRefused(error.cause);
  if (error instanceof ReportedSendError) {
    // Without a cause it was stopped before the chat existed.
    return error.cause === undefined || isSendRefused(error.cause);
  }
  if (error instanceof ApiError) {
    return (
      error.status >= 400 &&
      error.status < 500 &&
      !UNCLEAR_STATUSES.has(error.status)
    );
  }
  return (
    error instanceof CopilotAuthError ||
    error instanceof SendInFlightError ||
    error instanceof SessionStartingError ||
    error instanceof QueueFollowUpFullError
  );
}

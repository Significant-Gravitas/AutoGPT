import { ApiError } from "@/lib/api-error";
import { SentNowError } from "../components/SendAtReset/helpers";
import { CopilotAuthError } from "../helpers";
import { SendInFlightError } from "../stream/turnRuntime";
import { QueueFollowUpFullError } from "./queueFollowUpMessage";
import { ReportedSendError } from "./reportedSendError";

/** Whether a failed send surely went nowhere, so sending it again can't start
 *  a second turn. A request that failed in transit may have started one. */
export function isSendRefused(error: unknown): boolean {
  if (error instanceof SentNowError) return isSendRefused(error.cause);
  if (error instanceof ApiError) {
    return error.status >= 400 && error.status < 500;
  }
  return (
    // Thrown before the chat exists: no plan to run on, or still loading.
    error instanceof ReportedSendError ||
    error instanceof CopilotAuthError ||
    error instanceof SendInFlightError ||
    error instanceof QueueFollowUpFullError
  );
}

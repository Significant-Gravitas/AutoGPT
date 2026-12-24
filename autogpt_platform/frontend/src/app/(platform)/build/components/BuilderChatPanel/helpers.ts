import { isLegacyScheduleReply } from "@/app/(platform)/copilot/components/ToolChain/resultHelpers";
import type { ChatTransportResponse } from "@/app/api/__generated__/models/chatTransportResponse";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

export type DeploymentModelStatus =
  | "checking"
  | "available"
  | "missing"
  | "unknown";

interface TransportsQuery {
  isPending: boolean;
  isFetching: boolean;
  transports: ChatTransportResponse[] | undefined;
}

// Builder sessions only run on this server's own model (the platform
// transport). A connected ChatGPT plan does not open them up, so it doesn't
// count here. "unknown" means the check itself failed.
export function getDeploymentModelStatus({
  isPending,
  isFetching,
  transports,
}: TransportsQuery): DeploymentModelStatus {
  if (transports) {
    const isAvailable = transports.some(
      (transport) =>
        transport.auth_provider === "platform" && transport.available,
    );
    if (!isAvailable) return "missing";
    // A cached "available" can be stale (the model may have gone since the
    // panel last opened), and the agent it lets us create can't be taken
    // back, so wait for the refetch.
    return isFetching ? "checking" : "available";
  }
  return isPending || isFetching ? "checking" : "unknown";
}

export function isNoModelError(error: unknown) {
  return (
    error instanceof ApiError &&
    error.status === 503 &&
    error.response?.detail === "chat_transport_not_configured"
  );
}

/** The backend refused a follow-up because its turn had already ended. */
export function isQueueRefusal(error: unknown) {
  return error instanceof Error && error.name === "QueueFollowUpNotActiveError";
}

/**
 * The run a run_agent reply started, for the builder to follow, or null: a
 * started run has execution_id at the top level and a waited one nests it
 * under execution. A schedule has no run to follow, and a chat saved before
 * schedules got their own reply holds its id in execution_id.
 */
export function runToFollow(output: Record<string, unknown>): string | null {
  if (isLegacyScheduleReply(output)) return null;
  const direct = output.execution_id;
  const nested = (output.execution as Record<string, unknown> | null)
    ?.execution_id;
  const execID = typeof direct === "string" ? direct : nested;
  return typeof execID === "string" && /^[\w-]+$/i.test(execID) ? execID : null;
}

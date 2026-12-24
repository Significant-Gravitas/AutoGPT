import { signOutIfRefused } from "@/lib/auth/account-banned";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { environment } from "@/services/environment";
import {
  organizationRefusalMessage,
  withRefusedScopeHandling,
} from "@/services/org-team/lost-organization";
import { v4 as uuidv4 } from "uuid";

import { heldMessageIsTaken } from "../chatRequestOrder";
import { getCopilotAuthHeaders, type CopilotTenantScope } from "../helpers";

export interface QueueFollowUpResult {
  buffer_length: number;
  max_buffer_length: number;
  turn_in_flight: boolean;
}

export class QueueFollowUpNotActiveError extends Error {
  constructor() {
    super("Session has no active turn to queue against.");
    this.name = "QueueFollowUpNotActiveError";
  }
}

export class QueueFollowUpFullError extends Error {
  constructor() {
    super(
      "This conversation has too many messages waiting; wait for earlier ones to be processed",
    );
    this.name = "QueueFollowUpFullError";
  }
}

/**
 * POST a follow-up message to the dedicated pending-message endpoint when
 * the client believes a turn is already in flight.
 */
export async function queueFollowUpMessage(
  sessionId: string,
  message: string,
  scope?: CopilotTenantScope,
): Promise<QueueFollowUpResult> {
  if (!(await heldMessageIsTaken(sessionId))) {
    throw new QueueFollowUpNotActiveError();
  }
  const url = `${environment.getAGPTServerBaseUrl()}/api/chat/sessions/${sessionId}/messages/pending`;
  const res = await withRefusedScopeHandling(fetch)(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(await getCopilotAuthHeaders(scope)),
    },
    body: JSON.stringify({
      message,
      context: null,
      file_ids: null,
      // Idempotency key: a retransmit of this request is queued only once.
      // Options force uuid's getRandomValues path, which (unlike
      // crypto.randomUUID) exists on plain-HTTP LAN origins.
      message_id: uuidv4({}),
    }),
  });

  if (res.status === 200) {
    const result = (await res.json()) as QueueFollowUpResult;
    if (!result.turn_in_flight) {
      throw new QueueFollowUpNotActiveError();
    }
    return result;
  }

  if (res.status === 409) {
    throw new QueueFollowUpNotActiveError();
  }

  // Kept as a 402, so the send's notice offers a plan.
  if (res.status === 402) {
    const refusal: unknown = await res.json().catch(() => null);
    throw new ApiError("Payment Required", res.status, refusal);
  }

  if (res.status === 401 || res.status === 403) {
    const refusal: unknown = await res.json().catch(() => null);
    signOutIfRefused(res.status, refusal);
    // An organization the sender lost, or an archived one, said in their
    // words, for the composer's toast.
    const organizationRefusal = organizationRefusalMessage(res.status, refusal);
    if (organizationRefusal) {
      throw new ApiError(organizationRefusal, res.status, refusal);
    }
  }

  if (res.status === 503) {
    throw new Error(
      "This conversation is temporarily unavailable; try again shortly",
    );
  }

  if (
    res.status === 429 &&
    res.headers.get("X-Error-Code") === "pending_buffer_full"
  ) {
    throw new QueueFollowUpFullError();
  }

  throw new Error(`Expected 200 from /messages/pending; got ${res.status}`);
}

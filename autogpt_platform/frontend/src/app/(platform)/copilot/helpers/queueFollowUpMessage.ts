import { ApiError } from "@/lib/api-error";
import { signOutIfRefused } from "@/lib/auth/account-banned";
import { environment } from "@/services/environment";
import { v4 as uuidv4 } from "uuid";

import { getCopilotAuthHeaders } from "../helpers";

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
): Promise<QueueFollowUpResult> {
  const url = `${environment.getAGPTServerBaseUrl()}/api/chat/sessions/${sessionId}/messages/pending`;
  const res = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(await getCopilotAuthHeaders()),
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

  if (res.status === 402) {
    const body = await res.json().catch(() => null);
    throw new ApiError("A plan is required to send", 402, body);
  }

  if (res.status === 401 || res.status === 403) {
    signOutIfRefused(res.status, await res.json().catch(() => null));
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

import { environment } from "@/services/environment";

import { getCopilotAuthHeaders } from "../helpers";

/** Goes by the plan, and counts towards the usage, of the organization the
 *  chat is in, as its messages do, whichever one is open. */
export async function synthesizeSpeech(
  text: string,
  sessionId: string | null,
  organizationId: string | null,
): Promise<Blob> {
  const response = await fetch(
    `${environment.getAGPTServerBaseUrl()}/api/chat/speech`,
    {
      method: "POST",
      headers: {
        ...(await getCopilotAuthHeaders({ organizationId, teamId: null })),
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ text, session_id: sessionId }),
    },
  );

  if (!response.ok) {
    throw new Error(speechFailure(response.status));
  }

  return response.blob();
}

export async function transcribeUtterance(audio: Blob): Promise<string> {
  const body = new FormData();
  body.append("audio", audio);

  const response = await fetch("/api/transcribe", { method: "POST", body });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || "Transcription failed");
  }

  const data = await response.json();
  return typeof data.text === "string" ? data.text : "";
}

/**
 * The spend pre-flight refuses before it synthesises, so these are the
 * statuses a user actually meets. A bare code tells them nothing about what
 * to do next.
 */
function speechFailure(status: number): string {
  if (status === 429) {
    return "You've reached your usage limit — voice replies are paused until it resets.";
  }
  if (status === 402) {
    return "Voice replies need an active AutoGPT subscription.";
  }
  if (status === 503) {
    return "Voice replies are unavailable right now. Try again shortly.";
  }
  return `Speech synthesis failed (${status})`;
}

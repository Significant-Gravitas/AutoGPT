import type { UIMessage } from "ai";

export interface ChatReport {
  fromSessionID: string;
  fromExpertID: string | null;
  fromName: string;
  title: string;
  held: boolean;
}

// A report another chat left for Otto rides its row's `metadata.report` (see
// the backend's `PendingReport`); the row's text is what Otto received.
export function getChatReport(metadata: unknown): ChatReport | null {
  if (!metadata || typeof metadata !== "object") return null;
  const report = (metadata as { report?: unknown }).report;
  if (!report || typeof report !== "object") return null;
  const value = report as Record<string, unknown>;
  if (
    typeof value.from_session_id !== "string" ||
    typeof value.from_name !== "string" ||
    typeof value.title !== "string"
  )
    return null;
  return {
    fromSessionID: value.from_session_id,
    fromExpertID:
      typeof value.from_expert_id === "string" ? value.from_expert_id : null,
    fromName: value.from_name,
    title: value.title,
    held: value.held === true,
  };
}

export function getReportText(message: UIMessage): string {
  return message.parts
    .map((part) => (part.type === "text" ? part.text : ""))
    .join("");
}

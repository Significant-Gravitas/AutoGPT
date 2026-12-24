import { apiRequest } from "./client";

// Only the fields the app reads; see backend/data/human_review.py.
export interface PendingReview {
  node_exec_id: string;
  node_id?: string;
  graph_exec_id: string | null;
  session_id: string | null;
  payload: unknown;
  status: "WAITING" | "APPROVED" | "REJECTED";
  created_at: string;
}

export type ChatRule = "allow" | "judge";
export type RuleScope = "chat" | "expert" | "team";

export interface ReviewAnswer {
  node_exec_id: string;
  approved: boolean;
  chat_rule?: ChatRule | null;
  chat_rule_scope?: RuleScope;
}

export interface ReviewResult {
  approved_count: number;
  rejected_count: number;
  failed_count: number;
  error?: string | null;
  /** The answer starts no turn yet: other cards in the chat still wait. */
  awaiting_other_cards?: boolean;
}

export const reviewKeys = {
  session: (sessionID: string) => ["reviews", "session", sessionID] as const,
  answered: (sessionID: string) => ["reviews", "answered", sessionID] as const,
};

function sessionPath(sessionID: string) {
  return `/api/review/session/${encodeURIComponent(sessionID)}`;
}

/** The cards a chat waits on, oldest first. */
export function listChatReviews(sessionID: string) {
  return apiRequest<PendingReview[]>(sessionPath(sessionID));
}

/** Cards answered in a chat whose calls have not run yet. */
export function listAnsweredChatReviews(sessionID: string) {
  return apiRequest<PendingReview[]>(`${sessionPath(sessionID)}/answered`);
}

export function answerReviews(
  reviews: ReviewAnswer[],
  { waitForOtherCards = false }: { waitForOtherCards?: boolean } = {},
) {
  return apiRequest<ReviewResult>("/api/review/action", {
    method: "POST",
    body: {
      reviews,
      ...(waitForOtherCards ? { wait_for_other_cards: true } : {}),
    },
  });
}

/** Starts the chat's turn with the cards answered so far; the rest keep waiting. */
export function continueWithAnswers(sessionID: string) {
  return apiRequest<void>(`${sessionPath(sessionID)}/continue`, { method: "POST" });
}

"use client";

import type { PublicChatSessionMetadata } from "@/app/api/__generated__/models/publicChatSessionMetadata";
import { createContext } from "react";

const ONBOARDING_INTERVIEW_KIND = "onboarding_interview";

/** The transcript is an onboarding interview's: Otto's words show as plain
 *  text, and his lookups read as one plain line each. */
export const InterviewSurfaceContext = createContext(false);

export function isOnboardingInterviewSession(
  metadata: PublicChatSessionMetadata | null | undefined,
) {
  return metadata?.kind === ONBOARDING_INTERVIEW_KIND;
}

// Interviews this tab started, known before their session is read, so the
// copilot page shows one as an interview from its first paint.
const interviewSessionIds = new Set<string>();

export function rememberInterviewSession(sessionId: string) {
  interviewSessionIds.add(sessionId);
}

export function isRememberedInterviewSession(
  sessionId: string | null | undefined,
) {
  return !!sessionId && interviewSessionIds.has(sessionId);
}

export function forgetInterviewSessions() {
  interviewSessionIds.clear();
}

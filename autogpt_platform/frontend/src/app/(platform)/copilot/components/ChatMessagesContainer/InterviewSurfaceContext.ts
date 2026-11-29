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

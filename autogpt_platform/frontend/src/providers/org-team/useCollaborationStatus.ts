"use client";

import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { useState } from "react";

/**
 * Whether organizations are on for `userID`, as the server last said. An
 * answer holds until the next one: flags being asked for again, or an answer
 * that leaves this one out while the flag service is down, doesn't turn
 * organizations off under someone working in one.
 */
export function useCollaborationStatus(userID: string | null) {
  const { enabled, ready, answered } = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  const [last, setLast] = useState({ userID, enabled, answered });

  // Set while rendering, as React advises for state that follows an input.
  if (answered || last.userID !== userID) {
    if (
      last.userID !== userID ||
      last.enabled !== enabled ||
      last.answered !== answered
    ) {
      setLast({ userID, enabled, answered });
    }
    return { enabled, ready, answered };
  }
  if (last.answered) return { ...last, ready: true };
  return { enabled, ready, answered };
}

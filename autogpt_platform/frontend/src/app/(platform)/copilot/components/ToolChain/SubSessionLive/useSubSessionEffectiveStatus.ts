"use client";

import { getBackgroundOutcome } from "../subSessionStatus";
import { liveStatusOf } from "./helpers";
import { useLiveSubSession } from "./useLiveSubSession";

/** A sub-session tool output freezes the status it had when the tool
 *  returned — a "running" card would say running forever after the work
 *  lands, and a "queued" one would say queued after it started. While the
 *  frozen status is running/queued, read the status off the polled session
 *  instead: queued while it waits for a slot, running once it runs, and
 *  completed once it goes idle.
 *
 *  Owns the poll through `useLiveSubSession` rather than piggybacking on a
 *  mounted live view: a minimal delegate card renders no live view, so this
 *  is the only thing left that can flip running → completed. On a full card
 *  it is the same query key, so the two share one poll. */
export function useSubSessionEffectiveStatus(
  subSessionId: string | null,
  status: string | null,
  background = false,
) {
  const stale = ["running", "queued"].includes(status?.toLowerCase() ?? "");
  const { session, isError, isPaused } = useLiveSubSession(
    subSessionId ?? "",
    stale && !!subSessionId,
    background,
  );
  if (!stale) return status;
  // The frozen status is only trustworthy while the poll can refute it. A
  // minimal card has no "Live updates paused" notice to fall back on, so a
  // dead poll has to show up in the pill or it reads as fact.
  if (isError || isPaused) return "unknown";
  if (!session) return status;
  if (background) {
    const outcome = getBackgroundOutcome(session);
    if (outcome) {
      return outcome === "timed_out" ? "timed out" : outcome;
    }
    const liveStatus = session.chat_status?.toLowerCase();
    return liveStatus === "running" || liveStatus === "queued"
      ? liveStatus
      : status;
  }
  return liveStatusOf(session);
}

"use client";

import type { ConfirmedProfile } from "@/app/api/__generated__/models/confirmedProfile";
import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";
import { Button } from "@/components/atoms/Button/Button";
import type { ReactNode } from "react";
import { SidePanel } from "./components/SidePanel";
import { panelStateOf, type ProfileEdits } from "./helpers";

export interface EndingData {
  details?: InterviewDetails | null;
  // The rows the person confirmed for a take already handed off.
  confirmed?: ConfirmedProfile | null;
}

interface Props {
  data: EndingData;
  isLeaving: boolean;
  // The step opened on an interview already over that can be put right no
  // more: the profile card shows read-only, and asks nothing again.
  isSettled?: boolean;
  onConfirm: (edits: ProfileEdits | null) => void;
  // The edits could not be saved: the way on without them.
  onLeaveWithoutChanges?: () => void;
  // The plain way on, when nothing was heard to show.
  fallback: ReactNode;
}

// How a call ends on screen in the profile card: the same card as the
// panel's, with every slot to confirm, or read-only once it can be put
// right no more.
export function InterviewEnding({
  data,
  isLeaving,
  isSettled = false,
  onConfirm,
  onLeaveWithoutChanges,
  fallback,
}: Props) {
  const details = data.details ?? null;
  const confirmed = data.confirmed ?? null;
  const state = panelStateOf(true, isSettled, details, false, confirmed);
  return (
    <div className="flex w-full flex-col items-center gap-3">
      {state === "empty" ? (
        fallback
      ) : (
        <SidePanel
          state={state}
          details={details}
          confirmed={confirmed}
          readAt={null}
          isLeaving={isLeaving}
          onConfirm={onConfirm}
        />
      )}
      {onLeaveWithoutChanges && (
        <Button
          variant="secondary"
          size="small"
          disabled={isLeaving}
          onClick={onLeaveWithoutChanges}
        >
          Continue without my changes
        </Button>
      )}
    </div>
  );
}

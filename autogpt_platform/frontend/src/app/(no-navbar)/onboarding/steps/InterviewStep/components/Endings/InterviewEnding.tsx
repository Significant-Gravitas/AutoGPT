"use client";

import type { ConfirmedProfile } from "@/app/api/__generated__/models/confirmedProfile";
import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { ReactNode } from "react";
import { ProfileCardEnding } from "./components/ProfileCardEnding";
import { SettledEnding } from "./components/SettledEnding";
import {
  confirmedRowsOf,
  type EndingArm,
  ENDING_NAMES,
  type ProfileEdits,
  profileSlotsOf,
  settledViewOf,
} from "./helpers";

export interface EndingData {
  details?: InterviewDetails | null;
  // The rows the person confirmed for a take already handed off.
  confirmed?: ConfirmedProfile | null;
}

interface Props {
  arm: EndingArm | null;
  data: EndingData;
  isLeaving: boolean;
  isTesterPick: boolean;
  // The step opened on an interview already over that can be put right no
  // more: the profile card shows read-only, and asks nothing again.
  isSettled?: boolean;
  onConfirm: (edits: ProfileEdits | null) => void;
  // The edits could not be saved: the way on without them.
  onLeaveWithoutChanges?: () => void;
  // The plain way on, for an arm with no screen here and an arm whose data
  // did not come.
  fallback: ReactNode;
  // The way to do the interview over, under the ending.
  startOver?: ReactNode;
}

// How the interview ends on screen in a profile card: a call's, and the
// typed interview's.
export function InterviewEnding({
  arm,
  data,
  isLeaving,
  isTesterPick,
  isSettled = false,
  onConfirm,
  onLeaveWithoutChanges,
  fallback,
  startOver,
}: Props) {
  const isSettledCard = isSettled && arm === "02-profile-card";
  const settled = isSettledCard
    ? settledViewOf(arm, data.details ?? null, data.confirmed)
    : null;
  const screen = isSettledCard
    ? settled && (
        <SettledEnding
          view={settled}
          isLeaving={isLeaving}
          onContinue={() => onConfirm(null)}
        />
      )
    : armScreen({ arm, data, isLeaving, onConfirm });
  return (
    <div className="flex w-full flex-col items-center gap-3">
      {screen ?? fallback}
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
      {startOver}
      {arm && isTesterPick && (
        <Text variant="small" tone="muted" align="center">
          Ending: {ENDING_NAMES[arm]} (tester pick)
        </Text>
      )}
    </div>
  );
}

function armScreen({
  arm,
  data,
  isLeaving,
  onConfirm,
}: Omit<
  Props,
  | "isTesterPick"
  | "isSettled"
  | "startOver"
  | "fallback"
  | "onLeaveWithoutChanges"
>) {
  const details = data.details ?? null;
  switch (arm) {
    case "02-profile-card": {
      const rows = confirmedRowsOf(details, data.confirmed);
      if (rows.length === 0) return null;
      return (
        <ProfileCardEnding
          key={rows.map((row) => `${row.key}:${row.value}`).join("|")}
          rows={rows}
          heard={profileSlotsOf(details)}
          isLeaving={isLeaving}
          onConfirm={onConfirm}
        />
      );
    }
    default:
      return null;
  }
}

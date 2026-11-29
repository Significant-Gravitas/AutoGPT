"use client";

import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";
import type { ReactNode } from "react";
import {
  type PanelState,
  profileRowsOf,
  profileSlotsOf,
  settledViewOf,
} from "../helpers";
import { ProfilePanelConfirm } from "./ProfilePanel/ProfilePanelConfirm";
import { ProfilePanelLive } from "./ProfilePanel/ProfilePanelLive";
import { SettledEnding } from "./SettledEnding";

interface Props {
  state: PanelState;
  details: InterviewDetails | null;
  readAt: number | null;
  isLeaving: boolean;
  onConfirm: (corrections: string | null) => void;
  // By the panel's button: a failed finish and the way on without the
  // edits.
  footer?: ReactNode;
}

// The profile beside the typed chat on a wide screen, from the first
// message to the way on.
export function SidePanel({
  state,
  details,
  readAt,
  isLeaving,
  onConfirm,
  footer,
}: Props) {
  const slots = profileSlotsOf(details);
  if (state === "confirm") {
    return (
      <ProfilePanelConfirm
        key={profileRowsOf(details)
          .map((row) => `${row.key}:${row.value}`)
          .join("|")}
        slots={slots}
        isLeaving={isLeaving}
        onConfirm={onConfirm}
        footer={footer}
      />
    );
  }
  const settled =
    state === "settled" ? settledViewOf("02-profile-card", details) : null;
  if (settled) {
    return (
      <div className="flex flex-col gap-2">
        <SettledEnding
          view={settled}
          isLeaving={isLeaving}
          onContinue={() => onConfirm(null)}
        />
        {footer}
      </div>
    );
  }
  return <ProfilePanelLive slots={slots} readAt={readAt} />;
}

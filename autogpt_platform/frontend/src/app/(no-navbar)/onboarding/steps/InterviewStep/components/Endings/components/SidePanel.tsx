"use client";

import type { ConfirmedProfile } from "@/app/api/__generated__/models/confirmedProfile";
import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";
import type { ReactNode } from "react";
import {
  confirmedRowsOf,
  confirmedSlotsOf,
  type PanelState,
  type ProfileConfirm,
  profileSlotsOf,
  settledViewOf,
} from "../helpers";
import { useDetectedTools } from "../useDetectedTools";
import { DetectedToolsChips } from "./ProfilePanel/components/DetectedToolsChips";
import { ProfilePanelConfirm } from "./ProfilePanel/ProfilePanelConfirm";
import { ProfilePanelLive } from "./ProfilePanel/ProfilePanelLive";
import { SettledEnding } from "./SettledEnding";

interface Props {
  state: PanelState;
  details: InterviewDetails | null;
  // The rows the person confirmed for a take already handed off, shown in
  // place of what Otto heard.
  confirmed?: ConfirmedProfile | null;
  readAt: number | null;
  isLeaving: boolean;
  onConfirm: ProfileConfirm;
  // By the panel's button: a failed finish and the way on without the
  // edits.
  footer?: ReactNode;
}

// The profile, from the first message to the way on: beside the chat or
// the call on a wide screen, and above it on a narrow one once the
// interview is over.
export function SidePanel({
  state,
  details,
  confirmed = null,
  readAt,
  isLeaving,
  onConfirm,
  footer,
}: Props) {
  const slots = profileSlotsOf(details);
  const { tools, mailProvider, dismiss } = useDetectedTools();
  const detectedTools =
    tools.length > 0 ? (
      <DetectedToolsChips
        tools={tools}
        mailProvider={mailProvider}
        onDismiss={dismiss}
      />
    ) : null;

  if (state === "confirm") {
    return (
      <ProfilePanelConfirm
        key={confirmedRowsOf(details, confirmed)
          .map((row) => `${row.key}:${row.value}`)
          .join("|")}
        slots={confirmedSlotsOf(details, confirmed)}
        heard={slots}
        isLeaving={isLeaving}
        onConfirm={onConfirm}
        footer={footer}
        detectedTools={detectedTools}
      />
    );
  }
  const settled =
    state === "settled" ? settledViewOf(details, confirmed) : null;
  if (settled) {
    return (
      <div className="flex flex-col gap-2">
        <SettledEnding
          view={settled}
          isLeaving={isLeaving}
          onContinue={() => onConfirm(null, false)}
        />
        {footer}
      </div>
    );
  }
  return (
    <ProfilePanelLive
      slots={slots}
      readAt={readAt}
      detectedTools={detectedTools}
    />
  );
}

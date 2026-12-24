"use client";

import type { ReactNode } from "react";
import type { ProfileRow } from "../../helpers";
import { useChangedSlots } from "../../useChangedSlots";
import { PanelFrame } from "./components/PanelFrame";
import { SlotRow } from "./components/SlotRow";

interface Props {
  slots: ProfileRow[];
  readAt: number | null;
  detectedTools?: ReactNode;
}

// Beside the typed chat while the interview runs: the five slots filling in,
// each new or changed one marked until the next read.
export function ProfilePanelLive({ slots, readAt, detectedTools }: Props) {
  const changed = useChangedSlots(slots, readAt);
  return (
    <PanelFrame title="What Otto has heard so far">
      {slots.map((slot) => (
        <SlotRow
          key={slot.key}
          slot={slot}
          isChanged={changed.includes(slot.key)}
          isEmptyQuiet
          extra={slot.key === "tools" ? detectedTools : null}
        />
      ))}
    </PanelFrame>
  );
}

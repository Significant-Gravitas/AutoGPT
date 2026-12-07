"use client";

import { ArrowExpand01Icon, RefreshIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import type { DesktopStreamValue } from "@/components/contextual/OutputRenderers/renderers/DesktopStreamRenderer";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { ComputerThumb } from "./ComputerThumb";
import { LiveScreen } from "./LiveScreen";
import type { ComputerMood } from "./useComputerFace";

interface Props {
  name: string;
  /** Null for Otto. */
  avatarUrl: string | null | undefined;
  color?: string | null;
  /** The owner's colour. */
  accentHex: string;
  isOtto: boolean;
  mood: ComputerMood;
  /** The live screen, once the computer is open. */
  stream: DesktopStreamValue | null;
  disabled: boolean;
  onOpen: () => void;
}

const MOOD_LABELS: Record<ComputerMood, string> = {
  asleep: "Asleep",
  waking: "Waking up…",
  awake: "Awake, screen off",
};

const AVATAR_SIZE = 20;

// One frame for both states, so opening the screen moves nothing.
const SHELL_CLASS =
  "flex w-full flex-col gap-3 rounded-2xl border border-border-base bg-surface p-2 pb-3 text-left";

/** The computer's one control: the machine with its owner's badge, the name
 *  and whether it is asleep, and one button that wakes it or opens its screen.
 *  The live screen then takes the machine's place in the same frame. */
export function ComputerCard({
  name,
  avatarUrl,
  color,
  accentHex,
  isOtto,
  mood,
  stream,
  disabled,
  onOpen,
}: Props) {
  const [expanded, setExpanded] = useState(false);
  const label = (
    <span className="flex min-w-0 flex-1 flex-col px-2">
      <OverflowText
        value={`${name}'s computer`}
        variant="body-md"
        tone="primary"
        overflow="fade"
      />
      <OverflowText
        value={stream ? "Awake, screen on" : MOOD_LABELS[mood]}
        variant="body"
        tone="muted"
        overflow="fade"
      />
    </span>
  );

  if (stream) {
    return (
      <div className={SHELL_CLASS}>
        <LiveScreen
          stream={stream}
          expanded={expanded}
          onCollapse={() => setExpanded(false)}
        />
        <div className="flex items-center gap-1 pr-1">
          {label}
          <Button
            variant="ghost"
            tone="quiet"
            size="icon-bar"
            shape="soft"
            leadingIcon={RefreshIcon}
            aria-label="Reconnect screen"
            loading={mood === "waking"}
            onClick={onOpen}
          />
          <Button
            variant="ghost"
            tone="quiet"
            size="icon-bar"
            shape="soft"
            leadingIcon={ArrowExpand01Icon}
            aria-label="Open large view"
            onClick={() => setExpanded(true)}
          />
        </div>
      </div>
    );
  }

  const avatar =
    isOtto && !avatarUrl ? (
      <AutopilotAvatar size={AVATAR_SIZE} />
    ) : (
      <ExpertAvatar
        name={name}
        avatarUrl={avatarUrl ?? null}
        color={color}
        size={AVATAR_SIZE}
      />
    );

  return (
    <div className={SHELL_CLASS}>
      <ComputerThumb mood={mood} badge={avatar} accentHex={accentHex} />
      <div className="flex items-center gap-2 pr-1">
        {label}
        <Button
          variant="primary"
          size="small"
          loading={mood === "waking"}
          disabled={disabled}
          onClick={onOpen}
        >
          {mood === "awake" ? "Open screen" : "Wake up"}
        </Button>
      </div>
    </div>
  );
}

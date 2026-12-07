"use client";

import { Text } from "@/components/atoms/Text/Text";
import {
  AUTOPILOT_HEX,
  getExpertTopicHex,
} from "@/components/molecules/ExpertAvatar/colors";
import { isDesktopStream } from "@/components/contextual/OutputRenderers/renderers/DesktopStreamRenderer";
import type { ContextPanelExpert } from "../../../../store";
import { useExpertMap } from "../../../../useExpertMap";
import { ComputerCard } from "./ComputerCard";
import { useComputerFace } from "./useComputerFace";

interface Props {
  sessionId: string;
  /** Null in a chat with Otto. */
  expert: ContextPanelExpert | null;
}

/** The chat's computer as one card: who it belongs to and whether it is
 *  asleep. A click wakes it; the live screen then takes the card's place. */
export function ComputerFace({ sessionId, expert }: Props) {
  const { stream, mood, isUnavailable, open } = useComputerFace(sessionId);
  const { expertsById } = useExpertMap();
  const identity = expert ? expertsById.get(expert.id) : undefined;
  const name = expert?.name ?? "Otto";

  function getHint() {
    if (isUnavailable) return "Computers are not set up on this deployment.";
    if (mood === "waking") return "This takes a few seconds.";
    if (mood === "awake") return `Open its screen to watch ${name} work.`;
    return `Wake it up to watch ${name} work.`;
  }

  const liveStream = stream
    ? { kind: "desktop_stream" as const, ...stream }
    : null;
  const screen = liveStream && isDesktopStream(liveStream) ? liveStream : null;

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto px-5 pt-4 pb-3">
      <ComputerCard
        name={name}
        avatarUrl={identity?.avatarUrl}
        color={identity?.color}
        accentHex={
          identity
            ? getExpertTopicHex({
                avatarUrl: identity.avatarUrl,
                role: identity.role,
              })
            : AUTOPILOT_HEX
        }
        isOtto={!expert}
        mood={mood}
        stream={screen}
        disabled={isUnavailable || mood === "waking"}
        onOpen={open}
      />
      <Text
        variant="small"
        tone={isUnavailable ? "warning" : "muted"}
        className="px-1"
      >
        {screen
          ? `${name} can see anything signed in here, so don't sign into personal accounts.`
          : getHint()}
      </Text>
    </div>
  );
}

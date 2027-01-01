"use client";

import { MessageAction } from "@/components/organisms/Message/Message";
import { StopIcon, VolumeHighIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { useTTSButton } from "./useTTSButton";

interface Props {
  text: string;
  sessionID: string | null;
  /** The chat's own, which what is spoken counts in: null for the person's. */
  organizationID: string | null;
}

export function TTSButton({ text, sessionID, organizationID }: Props) {
  const { canSpeak, offReason, isPlaying, toggle } = useTTSButton({
    text,
    sessionID,
    organizationID,
  });

  if (!canSpeak) return null;
  if (offReason)
    return (
      <ReadOnlyReasonTooltip reason={offReason}>
        <MessageAction label="Read aloud" disabled>
          <Icon icon={VolumeHighIcon} size={16} />
        </MessageAction>
      </ReadOnlyReasonTooltip>
    );

  return (
    <MessageAction
      tooltip={isPlaying ? "Stop reading" : "Read aloud"}
      onClick={toggle}
    >
      {isPlaying ? (
        <Icon icon={StopIcon} size={16} />
      ) : (
        <Icon icon={VolumeHighIcon} size={16} />
      )}
    </MessageAction>
  );
}

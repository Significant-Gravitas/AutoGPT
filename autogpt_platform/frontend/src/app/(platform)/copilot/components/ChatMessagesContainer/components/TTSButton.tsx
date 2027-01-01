"use client";

import { MessageAction } from "@/components/organisms/Message/Message";
import { StopIcon, VolumeHighIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useTTSButton } from "./useTTSButton";

interface Props {
  text: string;
  sessionID: string | null;
}

export function TTSButton({ text, sessionID }: Props) {
  const { canSpeak, offReason, isPlaying, toggle } = useTTSButton({
    text,
    sessionID,
  });

  if (!canSpeak) return null;
  if (offReason)
    return (
      <MessageAction
        label={`Read aloud. ${offReason}`}
        tooltip={offReason}
        aria-disabled
        className="cursor-not-allowed opacity-50 hover:bg-transparent"
      >
        <Icon icon={VolumeHighIcon} size={16} />
      </MessageAction>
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

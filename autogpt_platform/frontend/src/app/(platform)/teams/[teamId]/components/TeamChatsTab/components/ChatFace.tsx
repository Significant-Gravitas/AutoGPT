import type { ExpertIdentity } from "@/app/(platform)/copilot/useExpertMap";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";

interface Props {
  expert: ExpertIdentity | null | undefined;
  size: 28 | 32;
}

/** The face of whom a chat is with: Otto when there is no expert. */
export function ChatFace({ expert, size }: Props) {
  if (expert === undefined) {
    return <Skeleton className="size-8 shrink-0 rounded-full" />;
  }
  if (!expert) {
    return <AutopilotAvatar size={size} frame="outline" className="shrink-0" />;
  }
  return (
    <ExpertAvatar
      name={expert.name}
      avatarUrl={expert.avatarUrl}
      color={expert.color}
      size={size}
      frame="outline"
      className="shrink-0"
    />
  );
}

import { ExpertAvatar as SharedExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { cn } from "@/lib/utils";

interface Props {
  name: string;
  avatarUrl: string | null;
  color?: string | null;
  isAutopilot?: boolean;
  /** Identity still loading: a muted grey circle, no stand-in identity. */
  isLoading?: boolean;
  size?: "sm" | "bar" | "md";
}

const SIZES = {
  sm: { px: 24, className: "h-6 w-6" },
  bar: { px: 28, className: "h-7 w-7" },
  md: { px: 36, className: "h-9 w-9" },
};

export function ExpertAvatar({
  name,
  avatarUrl,
  color,
  isAutopilot,
  isLoading,
  size = "md",
}: Props) {
  const { px, className: sizeClass } = SIZES[size];
  const borderClass = "rounded-full border border-border-base";

  if (isLoading) {
    return (
      <span
        aria-hidden="true"
        className={cn("shrink-0 rounded-full bg-surface-hover", sizeClass)}
      />
    );
  }

  if (isAutopilot && !avatarUrl) {
    return <AutopilotAvatar size={px} className={borderClass} />;
  }

  return (
    <SharedExpertAvatar
      name={name}
      avatarUrl={avatarUrl}
      color={color}
      size={px}
      className={borderClass}
    />
  );
}

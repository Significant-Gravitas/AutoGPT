import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import { getTeamInitial, getTeamTileTone } from "./helpers";

interface Props {
  teamId: string;
  name: string;
  isDefault: boolean;
  size?: "small" | "large";
}

/** A team's initial on a tinted square, the same tint wherever it shows. */
export function TeamTile({ teamId, name, isDefault, size = "small" }: Props) {
  return (
    <span
      aria-hidden
      className={cn(
        "inline-flex shrink-0 items-center justify-center rounded-md",
        size === "large" ? "size-10" : "size-6",
        getTeamTileTone(teamId, isDefault),
      )}
    >
      <Text
        as="span"
        variant={size === "large" ? "large" : "small"}
        weight="semibold"
        tone="inherit"
      >
        {getTeamInitial(name)}
      </Text>
    </span>
  );
}

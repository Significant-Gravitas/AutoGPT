import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import { getTeamInitial, getTeamTileTone } from "./helpers";

const SIZES = {
  // A sidebar row's icon slot, which is larger on a phone.
  row: { box: "size-4.5 rounded max-md:size-5", text: "tiny" },
  small: { box: "size-6 rounded-md", text: "small" },
  large: { box: "size-10 rounded-md", text: "large" },
} as const;

interface Props {
  teamId: string;
  name: string;
  isDefault: boolean;
  size?: keyof typeof SIZES;
}

/** A team's initial on a tinted square, the same tint wherever it shows. */
export function TeamTile({ teamId, name, isDefault, size = "small" }: Props) {
  return (
    <span
      aria-hidden
      data-slot="team-tile"
      className={cn(
        "inline-flex shrink-0 items-center justify-center",
        SIZES[size].box,
        getTeamTileTone(teamId, isDefault),
      )}
    >
      <Text
        as="span"
        variant={SIZES[size].text}
        weight="semibold"
        tone="inherit"
      >
        {getTeamInitial(name)}
      </Text>
    </span>
  );
}

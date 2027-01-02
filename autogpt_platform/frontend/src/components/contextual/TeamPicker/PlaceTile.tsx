import { getTeamInitial } from "@/components/atoms/TeamTile/helpers";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { WorkPlace } from "./workPlace";

interface PlaceTileProps {
  place: WorkPlace;
  /** On a dark button the organization's square is an outline. */
  isOnDark?: boolean;
}

/** The place's square, at the size of a line of small text. */
export function PlaceTile({ place, isOnDark = false }: PlaceTileProps) {
  const { name, team } = place;
  if (!team) {
    return <OrganizationTile name={name} size="row" isOnDark={isOnDark} />;
  }
  return (
    // A team's tint is see-through, so a dark button needs a ground for it.
    <span className={cn("flex shrink-0 rounded", isOnDark && "bg-surface")}>
      <TeamTile
        teamId={team.id}
        name={name}
        isDefault={team.isDefault}
        size="row"
      />
    </span>
  );
}

interface OrganizationTileProps {
  name: string;
  size?: "row" | "small";
  isOnDark?: boolean;
}

export function OrganizationTile({
  name,
  size = "small",
  isOnDark = false,
}: OrganizationTileProps) {
  return (
    <span
      aria-hidden
      className={cn(
        "inline-flex shrink-0 items-center justify-center",
        size === "row" ? "size-4.5 rounded max-md:size-5" : "size-6 rounded-md",
        isOnDark ? "border border-current" : "bg-surface-inverse",
      )}
    >
      <Text
        as="span"
        variant={size === "row" ? "tiny" : "small"}
        weight="semibold"
        tone={isOnDark ? "inherit" : "inverse"}
      >
        {getTeamInitial(name)}
      </Text>
    </span>
  );
}

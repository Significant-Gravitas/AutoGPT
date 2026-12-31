import {
  UserGroupIcon,
  UserIcon,
  WorkflowSquare06Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

import type { PersonSpend } from "@/app/api/__generated__/models/personSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Icon } from "@/components/atoms/Icon/Icon";
import { getTeamInitial } from "@/components/atoms/TeamTile/helpers";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

type Size = "small" | "large";

interface PlaceTileProps {
  team: TeamSpend;
  orgName: string;
  isGeneral: boolean;
  size?: Size;
}

export function PlaceTile({
  team,
  orgName,
  isGeneral,
  size = "small",
}: PlaceTileProps) {
  if (!team.team_id) return <CompanyTile name={orgName} size={size} />;
  if (!team.team_name)
    return <QuietTile icon={UserGroupIcon} size={size} shape="square" />;
  return (
    <TeamTile
      teamId={team.team_id}
      name={team.team_name}
      isDefault={isGeneral}
      size={size}
    />
  );
}

function CompanyTile({ name, size }: { name: string; size: Size }) {
  return (
    <span
      aria-hidden
      className={
        size === "large"
          ? "inline-flex size-10 shrink-0 items-center justify-center rounded-md bg-surface-inverse text-foreground-inverse"
          : "inline-flex size-6 shrink-0 items-center justify-center rounded-md bg-surface-inverse text-foreground-inverse"
      }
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

export function PersonFace({
  person,
  size = "small",
}: {
  person: PersonSpend;
  size?: Size;
}) {
  if (!person.user_id)
    return <QuietTile icon={WorkflowSquare06Icon} size={size} shape="round" />;
  if (!person.name)
    return <QuietTile icon={UserIcon} size={size} shape="round" />;
  return (
    <Avatar className={size === "large" ? "h-10 w-10" : "h-7 w-7"}>
      <AvatarFallback>{person.name}</AvatarFallback>
    </Avatar>
  );
}

interface QuietTileProps {
  icon: IconSvgElement;
  size: Size;
  shape: "square" | "round";
}

function QuietTile({ icon, size, shape }: QuietTileProps) {
  const box = shape === "square" ? "rounded-md" : "rounded-full";
  const width =
    size === "large" ? "size-10" : shape === "square" ? "size-6" : "size-7";
  return (
    <span
      aria-hidden
      className={`inline-flex shrink-0 items-center justify-center bg-surface-hover ${box} ${width}`}
    >
      <Icon icon={icon} size={size === "large" ? 18 : 14} tone="muted" />
    </span>
  );
}

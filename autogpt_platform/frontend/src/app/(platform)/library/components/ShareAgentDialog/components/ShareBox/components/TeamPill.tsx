import {
  PlusSignIcon,
  SquareLock01Icon,
  UserMultipleIcon,
} from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import { isPrivateTeam } from "@/components/molecules/TeamRow/helpers";
import type { Team } from "@/services/org-team/store";

interface Props {
  team: Team;
  onPick: () => void;
}

export function TeamPill({ team, onPick }: Props) {
  const isPrivate = isPrivateTeam(team);
  const size = team.memberCount ?? null;
  const label = [
    `Add ${team.name}`,
    isPrivate && "private",
    team.isDefault && "everyone",
    size !== null && `${size} ${size === 1 ? "member" : "members"}`,
  ]
    .filter(Boolean)
    .join(", ");

  return (
    <button
      type="button"
      aria-label={label}
      onClick={onPick}
      className="inline-flex min-h-10 max-w-full items-center gap-2 rounded-pill border border-border-base bg-surface py-1.5 pr-3.5 pl-3 text-left transition-colors hover:bg-surface-muted focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none"
    >
      <Icon
        icon={PlusSignIcon}
        size={14}
        tone="secondary"
        className="shrink-0"
      />
      <TeamTile teamId={team.id} name={team.name} isDefault={team.isDefault} />
      <Text
        as="span"
        variant="body"
        weight="medium"
        className="min-w-0 break-words"
      >
        <bdi>{team.name}</bdi>
      </Text>
      {isPrivate ? (
        <Icon
          icon={SquareLock01Icon}
          size={12}
          tone="muted"
          data-slot="team-private-mark"
          className="shrink-0"
        />
      ) : null}
      {team.isDefault ? (
        <Text as="span" variant="small" tone="muted">
          Everyone
        </Text>
      ) : null}
      {size === null ? null : (
        <Text
          as="span"
          variant="small"
          tone="muted"
          className="inline-flex shrink-0 items-center gap-1"
        >
          <Icon icon={UserMultipleIcon} size={12} />
          {size}
        </Text>
      )}
    </button>
  );
}

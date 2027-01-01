import {
  ArrowRight01Icon,
  SquareLock01Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import NextLink from "next/link";
import type { ReactNode } from "react";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

import {
  describeRow,
  formatSize,
  formatWorkflows,
  getTeamHref,
  isPrivate,
} from "../../helpers";

interface Props {
  team: TeamResponse;
  orgName: string;
  // Joined on this visit, and still among the teams to join.
  hasJoined: boolean;
  isJoining: boolean;
  onJoin: (team: TeamResponse) => void;
  // The three dots, on a team the person can change.
  menu: ReactNode;
}

/** One team in the list. The whole row opens it, but for its buttons. */
export function GroupRow({
  team,
  orgName,
  hasJoined,
  isJoining,
  onJoin,
  menu,
}: Props) {
  const isClosed = !team.is_member && isPrivate(team);
  const name = (
    <Text as="span" variant="body" weight="medium" className="break-words">
      <bdi>{team.name}</bdi>
    </Text>
  );

  const line = describeRow(team, orgName);

  return (
    <li
      aria-label={team.name}
      data-testid="team-row"
      className="relative flex items-center gap-3 px-4 py-3 transition-colors duration-fast has-[[data-row]:hover]:bg-surface-hover md:grid md:grid-cols-[minmax(0,1fr)_6.5rem_7rem_7.5rem] md:gap-x-4"
    >
      <div className="flex min-w-0 flex-1 items-center gap-3">
        <TeamTile
          teamId={team.id}
          name={team.name}
          isDefault={team.is_default}
        />
        <div className="flex min-w-0 flex-col">
          <div className="flex min-w-0 flex-wrap items-baseline gap-x-2">
            {isClosed ? (
              name
            ) : (
              <NextLink
                href={getTeamHref(team.id)}
                data-row
                className="min-w-0 rounded-sm after:absolute after:inset-0 focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none"
              >
                {name}
              </NextLink>
            )}
            {isPrivate(team) ? (
              <span className="inline-flex shrink-0 items-baseline gap-1 text-foreground-secondary">
                <Icon
                  icon={SquareLock01Icon}
                  size={14}
                  className="self-center"
                />
                <Text as="span" variant="small" tone="secondary">
                  Private
                </Text>
              </span>
            ) : null}
            <Text
              as="span"
              variant="small"
              tone="muted"
              className="shrink-0 md:hidden"
            >
              {formatSize(team)}
            </Text>
          </div>
          {/* A phone has no column for the workflows, so a team with nothing
              written says them here. */}
          <Text
            variant="small"
            tone="secondary"
            className={line ? "line-clamp-2 md:line-clamp-1" : "md:hidden"}
          >
            {line || formatWorkflows(team)}
          </Text>
        </div>
      </div>
      <Text variant="small" tone="secondary" className="max-md:hidden">
        {formatSize(team)}
      </Text>
      <Text variant="small" tone="secondary" className="max-md:hidden">
        {formatWorkflows(team)}
      </Text>
      <div className="flex shrink-0 items-center justify-end gap-1">
        {hasJoined ? (
          <span className="inline-flex shrink-0 items-center gap-1 pr-1 text-success-foreground">
            <Icon icon={Tick02Icon} size={16} />
            <Text
              as="span"
              variant="small"
              weight="medium"
              tone="success-strong"
            >
              Joined
            </Text>
          </span>
        ) : team.is_member ? (
          menu ? null : (
            <Icon icon={ArrowRight01Icon} size={16} tone="subtle" />
          )
        ) : isClosed ? null : (
          <Button
            variant="secondary"
            size="small"
            loading={isJoining}
            aria-label={`Join ${team.name}`}
            className="relative z-raised"
            onClick={() => onJoin(team)}
          >
            Join
          </Button>
        )}
        {menu ? <span className="relative z-raised">{menu}</span> : null}
      </div>
    </li>
  );
}

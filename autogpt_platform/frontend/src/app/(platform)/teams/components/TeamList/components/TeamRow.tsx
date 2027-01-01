import { SquareLock01Icon } from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import {
  canJoin,
  describeTeam,
  formatAdmins,
  formatMembers,
  getTeamHref,
} from "../../../helpers";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { teamColumns } from "../helpers";

interface Props {
  team: TeamResponse;
  showAdmins: boolean;
  isJoining: boolean;
  onJoin: (team: TeamResponse) => void;
}

export function TeamRow({ team, showAdmins, isJoining, onJoin }: Props) {
  const isOpen = team.join_policy === "OPEN";
  const workflows =
    team.workflow_count == null ? "—" : String(team.workflow_count);

  return (
    <li
      data-testid="team-row"
      aria-label={team.name}
      className={cn(
        "grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1 border-t border-separator px-4 py-3",
        teamColumns(showAdmins),
      )}
    >
      <div className="flex min-w-0 items-center gap-3">
        <TeamTile
          teamId={team.id}
          name={team.name}
          isDefault={team.is_default}
        />
        <div className="flex min-w-0 flex-col">
          <Text variant="body" weight="medium" className="truncate">
            {team.name}
          </Text>
          <Text variant="small" tone="muted" className="truncate md:hidden">
            {describeTeam(team)}
          </Text>
        </div>
      </div>
      <Text variant="small" tone="secondary" className="hidden md:block">
        {isOpen ? (
          "Open"
        ) : (
          <span className="inline-flex items-center gap-1">
            <Icon icon={SquareLock01Icon} size={12} />
            Private
          </span>
        )}
      </Text>
      <Text variant="small" tone="secondary" className="hidden md:block">
        {formatMembers(team)}
      </Text>
      <Text variant="small" tone="secondary" className="hidden md:block">
        {workflows}
      </Text>
      {showAdmins ? (
        <Text
          variant="small"
          tone="secondary"
          className="hidden truncate md:block"
        >
          {formatAdmins(team)}
        </Text>
      ) : null}
      <div className="hidden md:block">
        <MemberStatus team={team} />
      </div>
      <div className="flex justify-end">
        <TeamAction team={team} isJoining={isJoining} onJoin={onJoin} />
      </div>
    </li>
  );
}

function MemberStatus({ team }: { team: TeamResponse }) {
  if (!team.is_member) {
    return (
      <Text variant="small" tone="muted">
        Not a member
      </Text>
    );
  }
  return (
    <Badge variant="success" size="small">
      {team.is_team_admin ? "Team admin" : "Member"}
    </Badge>
  );
}

function TeamAction({ team, isJoining, onJoin }: Omit<Props, "showAdmins">) {
  if (team.is_member) {
    return (
      <Button
        as="NextLink"
        href={getTeamHref(team.id)}
        variant="secondary"
        size="small"
      >
        Open
      </Button>
    );
  }
  if (!canJoin(team)) return null;
  return (
    <Button
      variant="ghost"
      size="small"
      loading={isJoining}
      onClick={() => onJoin(team)}
    >
      Join
    </Button>
  );
}

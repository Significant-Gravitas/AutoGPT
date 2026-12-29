import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import {
  Logout03Icon,
  MoreVerticalIcon,
  PauseIcon,
  PlayIcon,
} from "@hugeicons/core-free-icons";
import type { TeamExpertActions } from "./useTeamExpertActions";

interface Props {
  name: string;
  isPaused: boolean;
  permissions: TeamExpertPermissions;
  actions: TeamExpertActions;
  isReadOnly: boolean;
  isQuiet?: boolean;
}

/** The dots of a team's expert: only what the server lets this person do. */
export function TeamExpertMenu({
  name,
  isPaused,
  permissions,
  actions,
  isReadOnly,
  isQuiet = false,
}: Props) {
  if (!permissions.can_stop) return null;
  const canResume = isPaused && permissions.can_manage;

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          variant={isQuiet ? "ghost" : "secondary"}
          size="icon-sm"
          shape="soft"
          leadingIcon={MoreVerticalIcon}
          aria-label={`${name} actions`}
          withTooltip={false}
        />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" sideOffset={6}>
        {isPaused ? null : (
          <DropdownMenuItem
            disabled={actions.isChanging}
            onSelect={actions.pause}
          >
            <span className="flex items-center gap-2">
              <Icon icon={PauseIcon} size={14} />
              Pause
            </span>
          </DropdownMenuItem>
        )}
        {canResume ? (
          <DropdownMenuItem
            disabled={actions.isChanging || isReadOnly}
            onSelect={actions.resume}
          >
            <span className="flex items-center gap-2">
              <Icon icon={PlayIcon} size={14} />
              Resume
            </span>
          </DropdownMenuItem>
        ) : null}
        {isPaused && !canResume ? null : <DropdownMenuSeparator />}
        <DropdownMenuItem onSelect={actions.openFire} tone="error-strong">
          <span className="flex items-center gap-2">
            <Icon icon={Logout03Icon} size={14} />
            Fire {name}
          </span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

import { OffMenuItem } from "@/app/(platform)/components/PlanLine/OffMenuItem";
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
  PlugSocketIcon,
  Wallet01Icon,
} from "@hugeicons/core-free-icons";
import type { TeamExpertActions } from "@/services/experts/useTeamExpertActions";

interface Props {
  name: string;
  isPaused: boolean;
  permissions: TeamExpertPermissions;
  actions: TeamExpertActions;
  offReason: string | null;
  isQuiet?: boolean;
  /** Opens what the expert may use, where the page can show it. */
  onConnections?: () => void;
}

/** The dots of a team's expert: only what the server lets this person do. */
export function TeamExpertMenu({
  name,
  isPaused,
  permissions,
  actions,
  offReason,
  isQuiet = false,
  onConnections,
}: Props) {
  const { can_manage: canManage, can_stop: canStop } = permissions;
  if (!canManage && !canStop) return null;
  const canResume = isPaused && canManage;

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
        {onConnections ? (
          <DropdownMenuItem onSelect={onConnections}>
            <span className="flex items-center gap-2">
              <Icon icon={PlugSocketIcon} size={14} />
              Connections
            </span>
          </DropdownMenuItem>
        ) : null}
        {isPaused || !canStop ? null : (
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
        {canResume && offReason ? (
          <OffMenuItem label="Resume" reason={offReason} icon={PlayIcon} />
        ) : canResume ? (
          <DropdownMenuItem
            disabled={actions.isChanging}
            onSelect={actions.resume}
          >
            <span className="flex items-center gap-2">
              <Icon icon={PlayIcon} size={14} />
              Resume
            </span>
          </DropdownMenuItem>
        ) : null}
        {canManage ? (
          <DropdownMenuItem onSelect={actions.openBudget}>
            <span className="flex items-center gap-2">
              <Icon icon={Wallet01Icon} size={14} />
              Edit budget
            </span>
          </DropdownMenuItem>
        ) : null}
        {isPaused && !canManage && !onConnections ? null : (
          <DropdownMenuSeparator />
        )}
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

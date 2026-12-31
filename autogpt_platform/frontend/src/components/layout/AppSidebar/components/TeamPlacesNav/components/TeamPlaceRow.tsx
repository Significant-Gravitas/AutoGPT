import { SquareLock01Icon } from "@hugeicons/core-free-icons";
import Link from "next/link";

import { getTeamHref } from "@/app/(platform)/teams/helpers";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import {
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/molecules/Sidebar/Sidebar";
import { isPrivateTeam } from "@/components/molecules/TeamRow/helpers";
import type { Team } from "@/services/org-team/store";

interface Props {
  team: Team;
  isActive: boolean;
}

/** One of the person's teams; in the collapsed rail, its tile and a tooltip. */
export function TeamPlaceRow({ team, isActive }: Props) {
  return (
    <SidebarMenuItem>
      <SidebarMenuButton
        asChild
        tooltip={team.name}
        isActive={isActive}
        variant="nav"
      >
        <Link href={getTeamHref(team.id)}>
          {/* Not a span: the collapsed rail hides a button's spans, and the
              tile is the row's icon there. */}
          <div className="flex shrink-0">
            <TeamTile
              teamId={team.id}
              name={team.name}
              isDefault={team.isDefault}
              size="row"
            />
          </div>
          <span className="truncate">{team.name}</span>
          {team.isDefault ? (
            <Text
              as="span"
              variant="small"
              tone="muted"
              className="ml-auto shrink-0"
            >
              Everyone
            </Text>
          ) : null}
          {isPrivateTeam(team) ? (
            <Icon
              icon={SquareLock01Icon}
              size={12}
              tone="muted"
              role="img"
              aria-label="Private team"
              className="ml-auto shrink-0 group-data-[collapsible=icon]:hidden"
            />
          ) : null}
        </Link>
      </SidebarMenuButton>
    </SidebarMenuItem>
  );
}

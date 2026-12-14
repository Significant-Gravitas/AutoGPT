import { LockIcon } from "@hugeicons/core-free-icons";
import Link from "next/link";

import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import {
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/molecules/Sidebar/Sidebar";
import type { Team } from "@/services/org-team/store";

import { getTeamPlaceHref } from "../helpers";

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
        <Link href={getTeamPlaceHref(team.id)}>
          <TeamTile
            teamId={team.id}
            name={team.name}
            isDefault={team.isDefault}
            size="row"
          />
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
          {team.joinPolicy === "PRIVATE" ? (
            <Icon
              icon={LockIcon}
              size={12}
              tone="muted"
              role="img"
              aria-label="Private team"
              className="ml-auto shrink-0"
            />
          ) : null}
        </Link>
      </SidebarMenuButton>
    </SidebarMenuItem>
  );
}

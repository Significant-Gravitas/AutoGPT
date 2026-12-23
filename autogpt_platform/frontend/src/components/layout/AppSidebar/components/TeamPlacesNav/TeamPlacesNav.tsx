"use client";

import { Building03Icon } from "@hugeicons/core-free-icons";
import { motion, type Variants } from "framer-motion";
import Link from "next/link";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/molecules/Sidebar/Sidebar";

import { CollapsibleNavGroup } from "../CollapsibleNavGroup/CollapsibleNavGroup";
import { TeamPlaceRow } from "./components/TeamPlaceRow";
import { ALL_TEAMS_HREF, ALL_TEAMS_ROW, getAllTeamsLabel } from "./helpers";
import { useTeamPlacesNav } from "./useTeamPlacesNav";

interface Props {
  itemVariants: Variants;
}

/**
 * A company's teams, with organizations on: General, then the four teams the
 * person used most recently, then All teams. Nothing for a personal
 * organization.
 */
export function TeamPlacesNav({ itemVariants }: Props) {
  const { isShown, places, teamCount, activeRow } = useTeamPlacesNav();
  if (!isShown) return null;

  return (
    <motion.div variants={itemVariants}>
      <CollapsibleNavGroup label="Teams">
        <SidebarMenu>
          {places.map((team) => (
            <TeamPlaceRow
              key={team.id}
              team={team}
              isActive={activeRow === team.id}
            />
          ))}
          <SidebarMenuItem>
            <SidebarMenuButton
              asChild
              tooltip="All teams"
              isActive={activeRow === ALL_TEAMS_ROW}
              variant="nav"
            >
              <Link
                href={ALL_TEAMS_HREF}
                aria-label={getAllTeamsLabel(teamCount)}
              >
                <Icon
                  icon={Building03Icon}
                  tone="emphasis-soft"
                  className="size-4 group-data-[collapsible=icon]:size-4.5"
                />
                <span className="truncate">All teams</span>
                {teamCount !== null ? (
                  <Text
                    as="span"
                    variant="small"
                    tone="muted"
                    tabular
                    className="ml-auto shrink-0"
                  >
                    {teamCount}
                  </Text>
                ) : null}
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </CollapsibleNavGroup>
    </motion.div>
  );
}

"use client";

import { MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import NextLink from "next/link";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";

import { getTeamHref, isPrivate } from "../../helpers";

export type TeamDialog = "settings" | "people" | "leave";

interface Props {
  team: TeamResponse;
  onOpenDialog: (dialog: TeamDialog, team: TeamResponse) => void;
}

/** What someone who can change a team does with it from the list. */
export function TeamRowMenu({ team, onOpenDialog }: Props) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="icon-sm"
          tone="quiet"
          leadingIcon={MoreHorizontalIcon}
          aria-label={`${team.name} actions`}
        />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem onSelect={() => onOpenDialog("settings", team)}>
          Team settings
        </DropdownMenuItem>
        {!team.is_member && isPrivate(team) ? (
          // Its page opens for its members alone.
          <DropdownMenuItem onSelect={() => onOpenDialog("people", team)}>
            Add people
          </DropdownMenuItem>
        ) : (
          <DropdownMenuItem asChild>
            <NextLink href={`${getTeamHref(team.id)}?tab=members`}>
              Members
            </NextLink>
          </DropdownMenuItem>
        )}
        {team.is_member && !team.is_default ? (
          <DropdownMenuItem
            tone="error-strong"
            onSelect={() => onOpenDialog("leave", team)}
          >
            Leave
          </DropdownMenuItem>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

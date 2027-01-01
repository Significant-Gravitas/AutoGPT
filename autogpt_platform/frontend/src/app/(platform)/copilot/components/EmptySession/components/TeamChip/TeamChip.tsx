"use client";

import {
  ArrowDown01Icon,
  SquareLock01Icon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import { useRef } from "react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import { TeamMenu } from "@/components/contextual/TeamPicker/TeamMenu";
import { isPrivateTeam } from "@/components/molecules/TeamRow/helpers";
import { cn } from "@/lib/utils";
import type { Team } from "@/services/org-team/store";
import { CHIP_CLASS } from "../../../ChatInput/helpers";

interface Props {
  team: Team;
  teams: Team[];
  organizationName: string;
  onSelect: (teamID: string | null) => void;
  /** The field that takes focus after a pick. */
  composerID: string;
  onOpenChange?: (isOpen: boolean) => void;
  /** The place is settled: a chat is being created there. */
  isDisabled: boolean;
  className?: string;
}

const PRIVACY_NOTE = "Only you see the chat, wherever it starts.";

/** Where a new chat starts, and the menu (a drawer below lg) that changes it. */
export function TeamChip({
  team,
  teams,
  organizationName,
  onSelect,
  composerID,
  onOpenChange,
  isDisabled,
  className,
}: Props) {
  const hasPickedRef = useRef(false);

  // Once the closing animation ends, not at the pick: until then the page
  // behind the drawer is hidden from screen readers.
  function handleListClosed() {
    if (hasPickedRef.current) document.getElementById(composerID)?.focus();
  }

  return (
    <TeamMenu
      title="Start this chat in"
      teams={teams}
      selectedId={team.id}
      organizationName={organizationName}
      note={PRIVACY_NOTE}
      footer={
        <div className="mt-2 flex items-center gap-1.5 border-t border-separator px-2 pt-2 pb-1">
          <Icon icon={ViewOffSlashIcon} size={14} tone="secondary" />
          <Text variant="small" tone="secondary">
            {PRIVACY_NOTE}
          </Text>
        </div>
      }
      onSelect={(teamID) => {
        hasPickedRef.current = true;
        onSelect(teamID);
      }}
      onOpenChange={(isOpen) => {
        if (isOpen) hasPickedRef.current = false;
        onOpenChange?.(isOpen);
      }}
      onClosed={handleListClosed}
      // Focus goes back to the chip, unless the composer has just taken it.
      onCloseAutoFocus={(event) => {
        if (document.activeElement?.id === composerID) event.preventDefault();
      }}
      trigger={(props) => (
        <button
          type="button"
          aria-label={`Starting in ${team.name}. Change where this chat starts`}
          disabled={isDisabled}
          {...props}
          className={cn(
            CHIP_CLASS,
            "group max-w-full min-w-0 transition-colors hover:bg-canvas disabled:pointer-events-none",
            className,
          )}
        >
          <TeamTile
            teamId={team.id}
            name={team.name}
            isDefault={team.isDefault}
          />
          {isPrivateTeam(team) && (
            <Icon icon={SquareLock01Icon} size={14} tone="secondary" />
          )}
          <span dir="auto" className="min-w-0 truncate">
            {team.name}
          </span>
          <Icon
            icon={ArrowDown01Icon}
            tone="secondary"
            motion="transform"
            className="size-3.5 shrink-0 group-aria-expanded:rotate-180"
          />
        </button>
      )}
    />
  );
}

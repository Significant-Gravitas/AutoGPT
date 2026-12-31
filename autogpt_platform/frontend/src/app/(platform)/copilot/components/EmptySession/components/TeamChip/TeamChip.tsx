"use client";

import { ArrowDown01Icon, SquareLock01Icon } from "@hugeicons/core-free-icons";
import { forwardRef, type ComponentPropsWithoutRef } from "react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { isPrivateTeam } from "@/components/molecules/TeamRow/helpers";
import { cn } from "@/lib/utils";
import type { Team } from "@/services/org-team/store";
import { CHIP_CLASS } from "../../../ChatInput/helpers";
import { PlaceList } from "./components/PlaceList";
import type { ChatPlaces } from "../../chatPlace";
import { useTeamChip } from "./useTeamChip";

interface Props {
  places: ChatPlaces;
  onSelect: (teamID: string) => void;
  /** The field that takes focus after a pick. */
  composerID: string;
  onOpenChange?: (isOpen: boolean) => void;
  /** The place is settled: a chat is being created there. */
  isDisabled: boolean;
  className?: string;
}

const TITLE = "Start this chat in";

/** Where a new chat starts, and the menu (a drawer below lg) that changes it. */
export function TeamChip({
  places,
  onSelect,
  composerID,
  onOpenChange,
  isDisabled,
  className,
}: Props) {
  const {
    isMobile,
    isOpen,
    setIsOpen,
    handleSelect,
    handleListClosed,
    handleEscapeKeyDown,
    handleCloseAutoFocus,
  } = useTeamChip({ onSelect, composerID, onOpenChange });

  const list = (
    <PlaceList
      label={TITLE}
      places={places}
      isDrawer={isMobile}
      onSelect={handleSelect}
      onClosed={handleListClosed}
    />
  );

  if (isMobile) {
    return (
      <>
        <ChipButton
          team={places.selected}
          className={className}
          disabled={isDisabled}
          aria-haspopup="dialog"
          aria-expanded={isOpen}
          data-state={isOpen ? "open" : "closed"}
          onClick={() => setIsOpen(true)}
        />
        <Dialog
          title={TITLE}
          variant="compact"
          controlled={{ isOpen, set: setIsOpen }}
        >
          <Dialog.Content>{list}</Dialog.Content>
        </Dialog>
      </>
    );
  }

  return (
    <Popover open={isOpen} onOpenChange={setIsOpen}>
      <PopoverTrigger asChild>
        <ChipButton
          team={places.selected}
          className={className}
          disabled={isDisabled}
        />
      </PopoverTrigger>
      <PopoverContent
        align="start"
        aria-label={TITLE}
        collisionPadding={16}
        onEscapeKeyDown={handleEscapeKeyDown}
        onCloseAutoFocus={handleCloseAutoFocus}
        variant="menu"
        className="max-h-(--radix-popover-content-available-height) w-[21rem] overflow-y-auto"
      >
        <div className="p-2">{list}</div>
      </PopoverContent>
    </Popover>
  );
}

interface ChipButtonProps extends ComponentPropsWithoutRef<"button"> {
  team: Team;
}

const ChipButton = forwardRef<HTMLButtonElement, ChipButtonProps>(
  function ChipButton({ team, className, ...props }, ref) {
    return (
      <button
        ref={ref}
        type="button"
        aria-label={`Starting in ${team.name}. Change where this chat starts`}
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
          className="size-3.5 shrink-0 group-data-[state=open]:rotate-180"
        />
      </button>
    );
  },
);

"use client";

import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { type ReactNode, useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import {
  Popover,
  PopoverAnchor,
  PopoverContent,
} from "@/components/molecules/Popover/Popover";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import type { EarlierDay, EarlierDays } from "../../../../earlierDays";
import { capabilityLabel } from "../../../../helpers";
import type { Kept } from "../../../../keptVersion";
import { DayList } from "./DayList";
import { namesInPutBack } from "./helpers";
import { TermsDrawer } from "./TermsDrawer";
import { TermsMenu } from "./TermsMenu";
import { useKeepsPlace } from "./useKeepsPlace";

/** How a sentence calls a team: its name, or for one the person can't see,
 *  "This team" and "this team". */
export interface TeamNames {
  atStart: string;
  inside: string;
}

export interface TermsProps {
  names: TeamNames;
  /** The same in the sentences about putting it back. */
  putBackNames: TeamNames;
  capability: string;
  kept: Kept;
  /** The days it can be put back to. Null when there are none. */
  earlier: EarlierDays | null;
  onChangeLevel: (capability: string) => void;
  onChangeKept: (getsEveryChange: boolean) => void;
  onSendChanges: () => void;
  /** With what a message calls the team. */
  onPutBack: (day: EarlierDay, teamName: string) => void;
  onStop: () => void;
}

interface Props extends Omit<TermsProps, "putBackNames"> {
  head: ReactNode;
  isBusy: boolean;
  isDisabled: boolean;
}

/** A team's level, which opens everything about its access: a menu on a
 *  computer, a drawer on a phone. Each choice acts at once. */
export function TeamTerms({ head, isBusy, isDisabled, ...terms }: Props) {
  const isLarge = isLargeScreen(useBreakpoint());
  const [isDrawerOpen, setIsDrawerOpen] = useState(false);
  const [open, setOpen] = useState<"menu" | "days" | null>(null);
  const { place, focus } = useKeepsPlace(isBusy);
  // What was open in the other layout doesn't come back with it.
  if (!isLarge && open !== null) setOpen(null);
  if (isLarge && isDrawerOpen) setIsDrawerOpen(false);
  const putBackNames = namesInPutBack(terms.names);
  const level = capabilityLabel(terms.capability);
  const button = (
    <Button
      variant="ghost"
      size="row"
      loading={isBusy}
      disabled={isDisabled}
      aria-label={`${level}. What ${terms.names.inside} gets`}
      withTooltip={false}
      rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
      onClick={isLarge ? undefined : () => setIsDrawerOpen(true)}
    >
      {level}
    </Button>
  );

  if (isLarge) {
    return (
      <span ref={place} className="contents">
        <Popover
          modal
          open={open === "days" && terms.earlier !== null}
          onOpenChange={(isOpen) => setOpen(isOpen ? "days" : null)}
        >
          <DropdownMenu
            open={open === "menu"}
            // The item that opens the days closes the menu after it.
            onOpenChange={(isOpen) =>
              setOpen((now) => (isOpen ? "menu" : now === "menu" ? null : now))
            }
          >
            <PopoverAnchor asChild>
              <DropdownMenuTrigger asChild>{button}</DropdownMenuTrigger>
            </PopoverAnchor>
            <TermsMenu
              {...terms}
              putBackNames={putBackNames}
              onShowDays={() => setOpen("days")}
              // Its closing would take the keyboard back from the days.
              keepsFocus={open === "days"}
            />
          </DropdownMenu>
          {terms.earlier ? (
            <PopoverContent
              variant="menu"
              align="end"
              className="w-80"
              aria-label={`Put ${putBackNames.inside} back to an earlier day`}
              onCloseAutoFocus={(event) => {
                event.preventDefault();
                if (open === null) focus();
              }}
            >
              <DayList
                names={putBackNames}
                earlier={terms.earlier}
                getsEveryChange={terms.kept.kind === "every-change"}
                onPick={(day) => {
                  setOpen(null);
                  if (!day.isKept) terms.onPutBack(day, putBackNames.atStart);
                }}
                onCancel={() => setOpen("menu")}
              />
            </PopoverContent>
          ) : null}
        </Popover>
      </span>
    );
  }
  return (
    <span ref={place} className="contents">
      {button}
      <TermsDrawer
        {...terms}
        putBackNames={putBackNames}
        head={head}
        isOpen={isDrawerOpen}
        setIsOpen={setIsDrawerOpen}
      />
    </span>
  );
}

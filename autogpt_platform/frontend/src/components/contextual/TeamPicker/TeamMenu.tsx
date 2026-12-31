"use client";

import {
  useEffect,
  useState,
  type ComponentPropsWithoutRef,
  type ReactElement,
} from "react";

import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { useStableCallback } from "@/hooks/useStableCallback";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { isComposingEvent } from "@/lib/keyboard";
import { TeamList, type TeamListProps } from "./TeamList";

interface Props extends TeamListProps {
  /** The button that opens the list. It spreads the props it is given. */
  trigger: (props: ComponentPropsWithoutRef<"button">) => ReactElement;
  /** Set inside a dialog, which else keeps the menu from scrolling. */
  isInDialog?: boolean;
  align?: "start" | "end";
  onOpenChange?: (isOpen: boolean) => void;
  onCloseAutoFocus?: (event: Event) => void;
}

/** A button and its list of teams: a menu, or a drawer below lg. */
export function TeamMenu({
  trigger,
  isInDialog = false,
  align = "start",
  onOpenChange,
  onCloseAutoFocus,
  onSelect,
  ...list
}: Props) {
  const isDrawer = !isLargeScreen(useBreakpoint());
  const [isOpen, setOpen] = useState(false);

  // A trigger can go away while its list is open, such as the composer's when
  // a phone is turned: it must not count as open from then on.
  const handleRemoved = useStableCallback(() => onOpenChange?.(false));
  useEffect(() => handleRemoved, [handleRemoved]);

  function setIsOpen(next: boolean) {
    setOpen(next);
    onOpenChange?.(next);
  }

  function handleSelect(teamId: string | null) {
    onSelect(teamId);
    setIsOpen(false);
  }

  const content = (
    <TeamList {...list} isDrawer={isDrawer} onSelect={handleSelect} />
  );

  if (isDrawer) {
    return (
      <>
        {trigger({
          "aria-haspopup": "dialog",
          "aria-expanded": isOpen,
          onClick: () => setIsOpen(true),
        })}
        <Dialog
          title={list.title}
          variant="compact"
          controlled={{ isOpen, set: setIsOpen }}
        >
          <Dialog.Content>{content}</Dialog.Content>
        </Dialog>
      </>
    );
  }

  return (
    <Popover open={isOpen} onOpenChange={setIsOpen} modal={isInDialog}>
      <PopoverTrigger asChild>{trigger({})}</PopoverTrigger>
      <PopoverContent
        align={align}
        aria-label={list.title}
        collisionPadding={16}
        // While an IME composes, Escape drops its candidate and not the menu,
        // as in the drawer.
        onEscapeKeyDown={(event) => {
          if (isComposingEvent(event)) event.preventDefault();
        }}
        onCloseAutoFocus={onCloseAutoFocus}
        variant="menu"
        className="max-h-(--radix-popover-content-available-height) w-[21rem] overflow-y-auto"
      >
        <div className="p-2">{content}</div>
      </PopoverContent>
    </Popover>
  );
}

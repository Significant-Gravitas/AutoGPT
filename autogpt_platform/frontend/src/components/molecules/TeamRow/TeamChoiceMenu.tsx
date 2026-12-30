"use client";

import { Slot } from "@radix-ui/react-slot";
import { useState, type ReactElement } from "react";

import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { isComposingEvent } from "@/lib/keyboard";

import { TeamChoiceList, type Choice } from "./TeamChoiceList";

interface Props {
  label: string;
  choices: Choice[];
  selectedID: string;
  note?: string;
  align?: "start" | "end";
  /** The button that opens the list. */
  trigger: ReactElement;
  onOpenChange?: (isOpen: boolean) => void;
  onSelect: (id: string) => void;
}

/** A list of teams behind a button: a menu on a computer, a drawer on a
 *  phone. */
export function TeamChoiceMenu({
  label,
  choices,
  selectedID,
  note,
  align = "start",
  trigger,
  onOpenChange,
  onSelect,
}: Props) {
  const breakpoint = useBreakpoint();
  const isDrawer = breakpoint === "base" || breakpoint === "sm";
  const [isOpen, setOpen] = useState(false);

  function setIsOpen(next: boolean) {
    setOpen(next);
    onOpenChange?.(next);
  }

  const list = (
    <TeamChoiceList
      label={label}
      choices={choices}
      selectedID={selectedID}
      isDrawer={isDrawer}
      note={note}
      onSelect={(id) => {
        onSelect(id);
        setIsOpen(false);
      }}
    />
  );

  if (isDrawer) {
    return (
      <>
        <Slot
          aria-haspopup="dialog"
          aria-expanded={isOpen}
          data-state={isOpen ? "open" : "closed"}
          onClick={() => setIsOpen(true)}
        >
          {trigger}
        </Slot>
        <Dialog
          title={label}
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
      <PopoverTrigger asChild>{trigger}</PopoverTrigger>
      <PopoverContent
        align={align}
        aria-label={label}
        collisionPadding={16}
        variant="menu"
        className="max-h-(--radix-popover-content-available-height) w-[24rem] overflow-y-auto"
        onEscapeKeyDown={(event) => {
          // While an IME composes, Escape drops its candidate, not the menu.
          if (isComposingEvent(event)) event.preventDefault();
        }}
      >
        <div className="p-2">{list}</div>
      </PopoverContent>
    </Popover>
  );
}

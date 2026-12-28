import { useEffect, useRef, useState } from "react";
import { useStableCallback } from "@/hooks/useStableCallback";
import { isComposingEvent } from "@/lib/keyboard";
import { useIsMobile } from "../../../../useIsMobile";

interface Args {
  onSelect: (teamID: string | null) => void;
  composerID: string;
  onOpenChange?: (isOpen: boolean) => void;
}

export function useTeamChip({ onSelect, composerID, onOpenChange }: Args) {
  const isMobile = useIsMobile();
  const [isOpen, setOpen] = useState(false);
  const hasPickedRef = useRef(false);

  // A chip can go away while open, such as the composer's when a phone is
  // turned: it must not count as open from then on.
  const handleRemoved = useStableCallback(() => onOpenChange?.(false));
  useEffect(() => handleRemoved, [handleRemoved]);

  function setIsOpen(next: boolean) {
    if (next) hasPickedRef.current = false;
    setOpen(next);
    onOpenChange?.(next);
  }

  function handleSelect(teamID: string | null) {
    hasPickedRef.current = true;
    onSelect(teamID);
    setIsOpen(false);
  }

  // Once the closing animation ends, not at the pick: until then the page
  // behind the drawer is hidden from screen readers.
  function handleListClosed() {
    if (hasPickedRef.current) document.getElementById(composerID)?.focus();
  }

  // While an IME composes, Escape drops its candidate and not the menu, as in
  // the drawer.
  function handleEscapeKeyDown(event: KeyboardEvent) {
    if (isComposingEvent(event)) event.preventDefault();
  }

  // Focus goes back to the chip, unless the composer has just taken it.
  function handleCloseAutoFocus(event: Event) {
    if (document.activeElement?.id === composerID) event.preventDefault();
  }

  return {
    isMobile,
    isOpen,
    setIsOpen,
    handleSelect,
    handleListClosed,
    handleEscapeKeyDown,
    handleCloseAutoFocus,
  };
}

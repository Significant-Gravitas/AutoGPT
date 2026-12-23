import { useRef, useState } from "react";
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
    handleCloseAutoFocus,
  };
}

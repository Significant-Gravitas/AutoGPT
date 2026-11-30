import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { useIsHydrated } from "@/lib/hooks/useIsHydrated";
import { useState } from "react";
import { useReturnFocus } from "./useReturnFocus";

type Args = {
  controlled:
    | {
        isOpen: boolean;
        set: (open: boolean) => Promise<void> | void;
      }
    | undefined;
  forceOpen?: boolean;
  getFallbackOpener?: () => HTMLElement | null;
};

export function useDialogInternal({
  controlled,
  forceOpen = false,
  getFallbackOpener,
}: Args) {
  const [isOpen, setIsOpen] = useState(false);
  const open = forceOpen || (controlled ? controlled.isOpen : isOpen);

  const isLargeNow = isLargeScreen(useBreakpoint());
  const isHydrated = useIsHydrated();

  // A dialog takes the screen's form, a modal or a drawer, when it opens, and
  // keeps it until its content has finished closing: switching between them
  // remounts everything in it, and with it whatever was typed there, and
  // would cut short its closing animation. Opened again before then, it
  // keeps the same content and so the same form. A closed dialog follows
  // the screen, so opening it never swaps it, and the button just pressed,
  // out from under the user. Before the page hydrates the screen isn't
  // measured yet, so nothing is held then.
  const [openedAsLarge, setOpenedAsLarge] = useState<boolean | null>(null);
  const [isContentMounted, setIsContentMounted] = useState(false);
  const [wasOpen, setWasOpen] = useState(false);
  if (open !== wasOpen) {
    setWasOpen(open);
    if (open && isHydrated && !isContentMounted) setOpenedAsLarge(isLargeNow);
  } else if (open && isHydrated && openedAsLarge === null) {
    // Open since before the page hydrated: held once the screen is measured
    setOpenedAsLarge(isLargeNow);
  }
  const isHeld = open || isContentMounted;
  const isLgScreenUp = isHeld ? (openedAsLarge ?? isLargeNow) : isLargeNow;

  const { handleCloseAutoFocus } = useReturnFocus(
    open,
    isContentMounted,
    getFallbackOpener,
  );

  async function handleOpen() {
    if (controlled) {
      await controlled.set(true);
    } else {
      setIsOpen(true);
    }
  }

  async function handleClose() {
    if (controlled) {
      await controlled.set(false);
    } else {
      setIsOpen(false);
    }
  }

  return {
    isOpen: open,
    handleOpen,
    handleClose,
    handleCloseAutoFocus,
    isLgScreenUp,
    setIsContentMounted,
  };
}

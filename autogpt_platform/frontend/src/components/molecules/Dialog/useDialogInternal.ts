import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { useState, useSyncExternalStore } from "react";

type Args = {
  controlled:
    | {
        isOpen: boolean;
        set: (open: boolean) => Promise<void> | void;
      }
    | undefined;
  forceOpen?: boolean;
};

export function useDialogInternal({ controlled, forceOpen = false }: Args) {
  const [isOpen, setIsOpen] = useState(false);
  const open = forceOpen || (controlled ? controlled.isOpen : isOpen);

  const isLargeNow = isLargeScreen(useBreakpoint());
  const isHydrated = useSyncExternalStore(
    subscribeToNothing,
    () => true,
    () => false,
  );

  // A dialog takes the screen's form, a modal or a drawer, each time it
  // opens, and keeps it until it opens again: switching between them
  // remounts everything in it, and with it whatever was typed there, and
  // would cut short its closing animation. Before the page hydrates the
  // screen isn't measured yet, so nothing is held then.
  const [openedAsLarge, setOpenedAsLarge] = useState<boolean | null>(null);
  const [wasOpen, setWasOpen] = useState(false);
  if (open !== wasOpen) {
    setWasOpen(open);
    if (open && isHydrated) setOpenedAsLarge(isLargeNow);
  } else if (open && isHydrated && openedAsLarge === null) {
    setOpenedAsLarge(isLargeNow);
  }
  const isLgScreenUp = openedAsLarge ?? isLargeNow;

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
    isOpen: controlled ? controlled.isOpen : isOpen,
    handleOpen,
    handleClose,
    isLgScreenUp,
  };
}

function subscribeToNothing() {
  return () => {};
}

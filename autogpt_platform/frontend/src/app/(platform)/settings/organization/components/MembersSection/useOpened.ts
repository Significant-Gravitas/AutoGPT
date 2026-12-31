import { useEffect, useState } from "react";

// As long as the slowest of them takes to close: the drawer on a phone.
const CLOSING_MS = 500;

interface Opened<T> {
  item: T | null;
  isOpen: boolean;
  openings: number;
}

interface Args {
  /** What was opened goes from the page, and everything in it, once it has
   *  closed: for one that shows an invitation's link. */
  isDroppedWhenClosed?: boolean;
}

// What a panel or dialog is opened on. It keeps its item while it closes; a
// new `key` for each opening starts it afresh.
export function useOpened<T>({ isDroppedWhenClosed = false }: Args = {}) {
  const [opened, setOpened] = useState<Opened<T>>({
    item: null,
    isOpen: false,
    openings: 0,
  });
  const isLeftOver =
    isDroppedWhenClosed && !opened.isOpen && opened.item !== null;

  useEffect(() => {
    if (!isLeftOver) return;
    const timer = setTimeout(
      () => setOpened((last) => ({ ...last, item: null })),
      CLOSING_MS,
    );
    return () => clearTimeout(timer);
  }, [isLeftOver]);

  function open(item: T) {
    setOpened((last) => ({
      item,
      isOpen: true,
      openings: last.openings + 1,
    }));
  }

  function close() {
    setOpened((last) => ({ ...last, isOpen: false }));
  }

  return {
    item: opened.item,
    isOpen: opened.isOpen,
    key: opened.openings,
    open,
    close,
  };
}

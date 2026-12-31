import { useState } from "react";

interface Opened<T> {
  item: T;
  isOpen: boolean;
  openings: number;
}

// What a panel or dialog is opened on. It keeps its item while it closes; a
// new `key` for each opening starts it afresh.
export function useOpened<T>() {
  const [opened, setOpened] = useState<Opened<T> | null>(null);

  function open(item: T) {
    setOpened((last) => ({
      item,
      isOpen: true,
      openings: (last?.openings ?? 0) + 1,
    }));
  }

  function close() {
    setOpened((last) => last && { ...last, isOpen: false });
  }

  return {
    item: opened?.item ?? null,
    isOpen: opened?.isOpen ?? false,
    key: opened?.openings ?? 0,
    open,
    close,
  };
}

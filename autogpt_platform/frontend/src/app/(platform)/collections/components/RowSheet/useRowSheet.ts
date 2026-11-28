import { useState } from "react";

export interface OpenedRow {
  collectionID: string;
  rowID: string;
}

/** Which row the side panel shows; opening a linked row replaces it. */
export function useRowSheet() {
  const [opened, setOpened] = useState<OpenedRow | null>(null);
  return {
    opened,
    open(collectionID: string, rowID: string) {
      setOpened({ collectionID, rowID });
    },
    close() {
      setOpened(null);
    },
  };
}

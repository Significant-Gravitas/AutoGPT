import { useState } from "react";

export interface OpenedRow {
  collectionID: string;
  rowID: string;
  /** The collection the panel was first opened on, whose buttons it carries. */
  origin: string;
}

/** Which row the side panel shows; opening a linked row replaces it. */
export function useRowSheet() {
  const [opened, setOpened] = useState<OpenedRow | null>(null);
  return {
    opened,
    open(collectionID: string, rowID: string) {
      setOpened((current) => ({
        collectionID,
        rowID,
        origin: current?.origin ?? collectionID,
      }));
    },
    close() {
      setOpened(null);
    },
  };
}

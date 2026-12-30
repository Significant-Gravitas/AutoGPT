import { useState } from "react";
import { changedSlotKeys, type ProfileRow } from "./helpers";

interface Reads {
  readAt: number | null;
  previous: ProfileRow[];
  current: ProfileRow[];
}

// The slots whose value is new or changed since the read before, until the
// next read.
export function useChangedSlots(slots: ProfileRow[], readAt: number | null) {
  const [reads, setReads] = useState<Reads>({
    readAt: null,
    previous: [],
    current: [],
  });
  if (readAt !== null && readAt !== reads.readAt) {
    setReads({ readAt, previous: reads.current, current: slots });
  }
  return changedSlotKeys(reads.previous, reads.current);
}

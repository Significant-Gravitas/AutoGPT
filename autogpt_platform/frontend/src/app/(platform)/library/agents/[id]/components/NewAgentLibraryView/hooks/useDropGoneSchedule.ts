"use client";

import { useStableCallback } from "@/hooks/useStableCallback";
import { useEffect, useRef } from "react";

interface Args {
  scheduleID: string | null;
  schedules: { id: string }[] | undefined;
  listSettled: boolean;
  listReadAt: number;
  readList: () => unknown;
  onGone: () => void;
}

/**
 * Drops a selected schedule that is gone: deleted, here or elsewhere, or named
 * by an old link. A list that doesn't hold it is read once more first, as a
 * read from before the schedule was made doesn't know it yet. When a later
 * read lacks it too, the page falls back as it does with nothing selected.
 */
export function useDropGoneSchedule({
  scheduleID,
  schedules,
  listSettled,
  listReadAt,
  readList,
  onGone,
}: Args) {
  const unlisted =
    !!scheduleID &&
    listSettled &&
    !schedules?.some((schedule) => schedule.id === scheduleID);
  const dropSelection = useStableCallback(onGone);
  const readListAgain = useStableCallback(readList);
  // The read that first lacked the selected schedule, once it was read again.
  const lacked = useRef<{ scheduleID: string | null; readAt: number | null }>({
    scheduleID: null,
    readAt: null,
  });

  useEffect(() => {
    if (lacked.current.scheduleID !== scheduleID) {
      lacked.current = { scheduleID, readAt: null };
    }
    if (!unlisted) return;
    if (lacked.current.readAt === null) {
      lacked.current.readAt = listReadAt;
      readListAgain();
    } else if (listReadAt !== lacked.current.readAt) {
      dropSelection();
    }
  }, [scheduleID, unlisted, listReadAt, dropSelection, readListAgain]);
}

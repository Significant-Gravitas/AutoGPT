"use client";

import { useEffect, useState } from "react";

const LONGEST_WAIT_MS = 1000;

/** Whether to go on waiting for something: until it's there, or for a second
 *  at most. */
export function useBriefWait(isWaiting: boolean) {
  const [isOver, setIsOver] = useState(false);

  useEffect(() => {
    if (!isWaiting) return;
    const timer = setTimeout(() => setIsOver(true), LONGEST_WAIT_MS);
    return () => clearTimeout(timer);
  }, [isWaiting]);

  return isWaiting && !isOver;
}

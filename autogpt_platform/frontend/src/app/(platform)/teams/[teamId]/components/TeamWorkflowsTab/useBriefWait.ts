"use client";

import { useEffect, useState } from "react";

const LONGEST_WAIT_MS = 1000;

/** Whether to go on waiting for something: until it's there, or for a second
 *  at most. Once over it stays over, so asking again later hides nothing that
 *  shows already. */
export function useBriefWait(isWaiting: boolean) {
  const [isOver, setIsOver] = useState(!isWaiting);
  if (!isWaiting && !isOver) setIsOver(true);

  useEffect(() => {
    const timer = setTimeout(() => setIsOver(true), LONGEST_WAIT_MS);
    return () => clearTimeout(timer);
  }, []);

  return !isOver;
}

"use client";

import { useEffect, useRef } from "react";

// Tabs higher than this have their list on screen under them.
const HIGH_ENOUGH = 1 / 3;

/** Brings the tabs up once, for someone a link sent to one of them: on a phone
 *  what stands above them would fill the screen. */
export function useScrollToTabs(isWanted: boolean) {
  const tabsRef = useRef<HTMLDivElement>(null);
  const isDone = useRef(false);

  useEffect(() => {
    const tabs = tabsRef.current;
    if (!isWanted || isDone.current || !tabs) return;
    isDone.current = true;
    if (tabs.getBoundingClientRect().top > window.innerHeight * HIGH_ENOUGH) {
      tabs.scrollIntoView({ block: "start" });
    }
  }, [isWanted]);

  return tabsRef;
}

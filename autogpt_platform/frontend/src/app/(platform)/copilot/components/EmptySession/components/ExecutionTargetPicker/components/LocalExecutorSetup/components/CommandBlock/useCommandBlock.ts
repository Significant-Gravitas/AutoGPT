"use client";

import { useEffect, useRef, useState } from "react";

const SAYS_COPIED_FOR_MS = 2000;

type CopyState = "idle" | "copied" | "failed";

export function useCommandBlock(command: string) {
  const [copyState, setCopyState] = useState<CopyState>("idle");
  const backToIdle = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const isShown = useRef(false);

  useEffect(() => {
    isShown.current = true;
    return () => {
      isShown.current = false;
      clearTimeout(backToIdle.current);
    };
  }, []);

  async function copy() {
    clearTimeout(backToIdle.current);
    try {
      await navigator.clipboard.writeText(command);
    } catch {
      if (isShown.current) setCopyState("failed");
      return;
    }
    // The block can go while the clipboard is written to (another tab is
    // picked): a timer started then would outlive it.
    if (!isShown.current) return;
    setCopyState("copied");
    backToIdle.current = setTimeout(
      () => setCopyState("idle"),
      SAYS_COPIED_FOR_MS,
    );
  }

  return { copyState, copy };
}

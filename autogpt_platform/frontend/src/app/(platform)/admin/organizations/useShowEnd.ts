"use client";

import { useEffect, useRef } from "react";

/** Brings the end of a form into view with each new error: its foot, where the
 * error stands, would otherwise cover the last field on a small screen. */
export function useShowEnd<T extends HTMLElement>(error?: string | null) {
  const ref = useRef<T>(null);

  useEffect(() => {
    // Tests have no layout to scroll.
    if (error) ref.current?.scrollIntoView?.({ block: "end" });
  }, [error]);

  return ref;
}

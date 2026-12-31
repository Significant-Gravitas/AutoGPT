"use client";

import { useRef, useState } from "react";

/** Sends one thing at a time: a second press while the first is on its way
 * does nothing, also before the button shows that it is off. */
export function useSending() {
  const isUnderWay = useRef(false);
  const [isSending, setIsSending] = useState(false);

  async function send(action: () => Promise<void>) {
    if (isUnderWay.current) return;
    isUnderWay.current = true;
    setIsSending(true);
    try {
      await action();
    } finally {
      isUnderWay.current = false;
      setIsSending(false);
    }
  }

  return { isSending, send };
}

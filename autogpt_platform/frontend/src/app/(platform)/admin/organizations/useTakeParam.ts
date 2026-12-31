"use client";

import { useMountEffect } from "@/hooks/useMountEffect";

/** Hands over what a link here put in the page's address, and takes it out of
 * there, where histories and logs would keep it.
 *
 * Straight in the browser: nuqs drops an update that is made while the page
 * mounts after a link inside the app. */
export function useTakeParam(name: string, onTaken: (value: string) => void) {
  useMountEffect(() => {
    const url = new URL(window.location.href);
    const value = url.searchParams.get(name);
    if (value === null) return;
    url.searchParams.delete(name);
    window.history.replaceState(null, "", url);
    if (value) onTaken(value);
  });
}

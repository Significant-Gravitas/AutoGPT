"use client";

import { useMountEffect } from "@/hooks/useMountEffect";
import { isSharedPage } from "@/lib/share/page-policy";

/** Opens the app's own pages from a shared one with a full page load. The
 *  shared page's policy on pictures lasts as long as its document, and the
 *  other pages show pictures it doesn't allow. It sees only links: anything here
 *  that leaves another way uses `window.location`, never `router.push`. */
export function LeaveByPageLoad() {
  useMountEffect(() => {
    document.addEventListener("click", leave, true);
    return () => document.removeEventListener("click", leave, true);
  });
  return null;
}

function leave(event: MouseEvent) {
  if (event.button !== 0) return;
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const link =
    event.target instanceof Element
      ? event.target.closest<HTMLAnchorElement>("a[href]")
      : null;
  if (!link || (link.target && link.target !== "_self")) return;
  if (link.hasAttribute("download")) return;
  if (link.origin !== window.location.origin) return;
  if (isSharedPage(link.pathname)) return;
  event.preventDefault();
  window.location.assign(link.href);
}

"use client";

import { useEffect } from "react";
import { gtag } from "./gtag";
import { getPlainPageTitle } from "./page-title";

/**
 * Keeps the title Google's tag reports in step with the page. The tag reads
 * the tab's own title for a page view unless one is `set`, which the init
 * script does before the first; one given to `config` instead would stay for
 * every later page.
 */
export function GooglePageTitle() {
  useEffect(() => {
    let reported: string | null = null;

    function report() {
      const title = getPlainPageTitle();
      if (title === reported) return;
      if (gtag("set", { page_title: title })) reported = title;
    }

    report();
    const observer = new MutationObserver(report);
    observer.observe(document.head, {
      attributes: true,
      characterData: true,
      childList: true,
      subtree: true,
    });
    return () => observer.disconnect();
  }, []);

  return null;
}

import { MARKETPLACE_EXPERTS_HREF } from "@/lib/constants";

// Scroll targets for the Marketplace tab intro's "Browse featured agents".
// The hand-picked carousel is the preferred landing spot, but it is only
// rendered when something is actually featured — so the CTA falls back to the
// full listing rather than closing the card and moving nothing.
export const FEATURED_SECTION_ID = "marketplace-featured-agents";
export const AGENTS_SECTION_ID = "marketplace-all-agents";

// Links to the Experts list (Team page, an expert's back link) land on
// /marketplace#experts. That visit is for the list, so the intro waits for a
// plain visit instead of covering it.
const EXPERTS_HASH = MARKETPLACE_EXPERTS_HREF.slice(
  MARKETPLACE_EXPERTS_HREF.indexOf("#"),
);

export function isExpertsListVisit() {
  if (typeof window === "undefined") return false;
  return window.location.hash === EXPERTS_HASH;
}

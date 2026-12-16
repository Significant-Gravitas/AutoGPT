// Scroll targets for the Marketplace tab intro's "Browse featured agents".
// The hand-picked carousel is the preferred landing spot, but it is only
// rendered when something is actually featured — so the CTA falls back to the
// full listing rather than closing the card and moving nothing.
export const FEATURED_SECTION_ID = "marketplace-featured-agents";
export const AGENTS_SECTION_ID = "marketplace-all-agents";

// A link to one section of the page (#experts, #skills) means the visitor
// came for that section, so the intro would cover what they asked for.
export function isSectionVisit() {
  if (typeof window === "undefined") return false;
  return window.location.hash.length > 1;
}

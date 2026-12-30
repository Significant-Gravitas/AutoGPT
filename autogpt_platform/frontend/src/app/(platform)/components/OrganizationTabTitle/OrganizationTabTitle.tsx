"use client";

import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";

const SITE = "AutoGPT Platform";

interface Props {
  page: string;
  /** The tab's title outside an organization; the site's name without one. */
  otherwise?: string;
}

// The route's only <title>: its layout gives Next none, because Next's
// streams in after the page and would win.
export function OrganizationTabTitle({ page, otherwise }: Props) {
  const { active, isInOrganization } = useOrganizationPlaces();

  return (
    <title>
      {active && isInOrganization
        ? `${page} · ${active.name} – ${SITE}`
        : otherwise
          ? `${otherwise} – ${SITE}`
          : SITE}
    </title>
  );
}

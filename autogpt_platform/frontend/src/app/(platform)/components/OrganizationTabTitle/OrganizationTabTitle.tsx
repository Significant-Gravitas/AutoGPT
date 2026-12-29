"use client";

import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";

const SITE = "AutoGPT Platform";

interface Props {
  page: string;
  /** The tab's title outside an organization; the site's name without one. */
  otherwise?: string;
}

// The route's only <title>: its layout gives Next none, because Next's
// streams in after the page and would win.
export function OrganizationTabTitle({ page, otherwise }: Props) {
  const organizationName = useOrgTeamStore((state) =>
    isTeamOrgActive(state)
      ? state.orgs.find((org) => org.id === state.activeOrgID)?.name
      : undefined,
  );

  return (
    <title>
      {organizationName
        ? `${page} · ${organizationName} – ${SITE}`
        : otherwise
          ? `${otherwise} – ${SITE}`
          : SITE}
    </title>
  );
}

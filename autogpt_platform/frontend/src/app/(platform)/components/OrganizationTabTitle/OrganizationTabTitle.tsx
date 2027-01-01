"use client";

import {
  PLAIN_TITLE_ATTRIBUTE,
  SITE_TITLE,
} from "@/services/analytics/page-title";
import { SpokenTitle } from "../SpokenTitle/SpokenTitle";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";

interface Props {
  page: string;
  /** What scripts read in its place, for a page named after something people
   *  named: a team, say. Next's announcer reads that one too, the same for
   *  every team, so the page's own name is then said here. */
  plain?: string;
  /** The tab's title outside an organization; the site's name without one. */
  otherwise?: string;
}

// The route's only <title>: its layout gives Next none, because Next's
// streams in after the page and would win.
export function OrganizationTabTitle({ page, plain = page, otherwise }: Props) {
  const { active, isInOrganization } = useOrganizationPlaces();

  if (active && isInOrganization) {
    const plainTitle = { [PLAIN_TITLE_ATTRIBUTE]: `${plain} – ${SITE_TITLE}` };
    const title = `${page} · ${active.name} – ${SITE_TITLE}`;
    return (
      <>
        <title {...plainTitle}>{title}</title>
        {plain === page ? null : <SpokenTitle title={title} />}
      </>
    );
  }
  return (
    <title>{otherwise ? `${otherwise} – ${SITE_TITLE}` : SITE_TITLE}</title>
  );
}

import { usePathname } from "next/navigation";

import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import type {
  SectionNavGroup,
  SectionNavLink,
} from "@/components/layout/SectionNav/SectionNavItem";
import { InitialAvatar } from "@/components/layout/Navbar/components/AccountMenu/components/InitialAvatar";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { useOwnProfile } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOwnProfile";
import { useBillingStatus } from "@/hooks/useIsBillingEnabled";
import { matchesRoute } from "@/lib/utils";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

import { BILLING, MEMBERS, PROJECTS, SPEND, yourNavItems } from "./helpers";

export interface OrgAnswers {
  members?: string;
  billing?: string;
}

// In an organization, your own pages and the organization's stand apart. In
// your own place there is one list.
export function useSettingsSidebar(answers: OrgAnswers = {}) {
  const pathname = usePathname();
  const { isBillingEnabled, isResolved } = useBillingStatus();
  const hasSpend = isResolved && !isBillingEnabled;
  const { active, isInOrganization } = useOrganizationPlaces();
  const org = isInOrganization ? active : null;
  const { data: profile } = useOwnProfile();
  const isLocalPcEnabled = useGetFlag(Flag.LOCAL_PC_EXECUTOR);
  const isProjectsFlagOn = useGetFlag(Flag.LOCAL_PC_PROJECTS);
  const hasProjects = isLocalPcEnabled && isProjectsFlagOn;

  function withActive(items: SectionNavLink[]) {
    return items
      .filter((item) => item.href !== BILLING.href || isBillingEnabled)
      .filter((item) => item.href !== PROJECTS.href || hasProjects)
      .map((item) => ({
        ...item,
        isActive: matchesRoute(pathname, item.href),
      }));
  }

  const groups: SectionNavGroup[] = org
    ? [
        {
          owner: {
            id: "you",
            name: "You",
            picture: (
              <InitialAvatar
                src={profile?.avatar_url ?? undefined}
                name={profile?.name ?? undefined}
                username={profile?.username}
                className="size-4.5"
              />
            ),
          },
          items: withActive(yourNavItems.filter((item) => item !== BILLING)),
        },
        {
          owner: {
            id: org.id,
            name: org.name,
            picture: (
              <OrgTile name={org.name} avatarUrl={org.avatarUrl} size="small" />
            ),
          },
          items: withActive([
            { ...MEMBERS, answer: answers.members },
            { ...BILLING, answer: answers.billing },
            ...(hasSpend ? [SPEND] : []),
          ]),
        },
      ]
    : [{ items: withActive(yourNavItems) }];

  return { groups, org };
}

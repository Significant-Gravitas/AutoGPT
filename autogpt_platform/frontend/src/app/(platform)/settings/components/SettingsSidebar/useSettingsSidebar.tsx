import { usePathname, useSearchParams } from "next/navigation";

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

import { SPEND_TAB } from "../../organization/components/TeamOrgSettings/helpers";
import { BILLING, MEMBERS, SPEND, yourNavItems } from "./helpers";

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
  // Spend is a tab on the members' page, so the tab says which of them is open.
  const isSpendOpen =
    useSearchParams().get("tab") === SPEND_TAB &&
    hasSpend &&
    matchesRoute(pathname, MEMBERS.href);
  const { active, isInOrganization } = useOrganizationPlaces();
  const org = isInOrganization ? active : null;
  const { data: profile } = useOwnProfile();

  function withActive(items: SectionNavLink[]) {
    return items
      .filter((item) => item.href !== BILLING.href || isBillingEnabled)
      .map((item) => ({
        ...item,
        isActive: isSpendOpen
          ? item.href === SPEND.href
          : matchesRoute(pathname, item.href),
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

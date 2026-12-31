import { usePathname } from "next/navigation";

import { useGetV2GetUserProfile } from "@/app/api/__generated__/endpoints/store/store";
import { okData } from "@/app/api/helpers";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import type {
  SectionNavGroup,
  SectionNavLink,
} from "@/components/layout/SectionNav/SectionNavItem";
import { InitialAvatar } from "@/components/layout/Navbar/components/AccountMenu/components/InitialAvatar";
import { useBillingStatus } from "@/hooks/useIsBillingEnabled";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { matchesRoute } from "@/lib/utils";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";

import { BILLING, MEMBERS, SPEND, yourNavItems } from "./helpers";

export interface OrgAnswers {
  members?: string;
  billing?: string;
}

// In an organization, your own pages and the organization's stand apart. In
// your own place there is one list.
export function useSettingsSidebar(answers: OrgAnswers = {}) {
  const pathname = usePathname();
  const { user } = useAuth();
  const isOrgSettingsEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const { isBillingEnabled, isResolved } = useBillingStatus();
  const hasSpend = isResolved && !isBillingEnabled;
  const activeOrg = useOrgTeamStore(({ orgs, activeOrgID }) =>
    orgs.find((org) => org.id === activeOrgID),
  );
  const org =
    isOrgSettingsEnabled && activeOrg && !activeOrg.isPersonal
      ? activeOrg
      : null;
  const { data: profile } = useGetV2GetUserProfile({
    query: {
      select: okData,
      enabled: Boolean(user && org),
      queryKey: ["/api/store/profile", user?.id],
    },
  });

  function withActive(items: SectionNavLink[]) {
    return items
      .filter((item) => item.href !== BILLING.href || isBillingEnabled)
      .map((item) => ({
        ...item,
        isActive: matchesRoute(pathname, item.href),
      }));
  }

  const groups: SectionNavGroup[] = org
    ? [
        {
          owner: {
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

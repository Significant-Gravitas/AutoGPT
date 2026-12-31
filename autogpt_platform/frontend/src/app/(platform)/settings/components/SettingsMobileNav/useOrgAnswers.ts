import { useGetV2ListPendingInvitations } from "@/app/api/__generated__/endpoints/invitations/invitations";
import {
  useGetV2GetOrganizationPlan,
  useGetV2ListOrganizationMembers,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { useNowMinute } from "@/hooks/useNowMinute";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { splitInvitations } from "../../organization/components/MembersSection/helpers";
import { flagsToRole } from "../../organization/roleAccess";
import type { OrgAnswers } from "../SettingsSidebar/useSettingsSidebar";
import { billingAnswer } from "./helpers";

// What a phone's list says beside the organization's pages. The requests are
// the ones those pages make.
export function useOrgAnswers(): OrgAnswers {
  const { user } = useAuth();
  const isPhone = !isLargeScreen(useBreakpoint());
  const { active, isInOrganization } = useOrganizationPlaces();
  const org = isInOrganization ? active : null;
  const orgId = org?.id ?? "";
  const isShown = isPhone && isInOrganization;
  // An invitation runs out while the page is open.
  useNowMinute(isShown);

  const { data: members } = useGetV2ListOrganizationMembers(orgId, {
    query: { enabled: isShown, select: okData },
  });
  const me = members?.find((member) => member.user_id === user?.id);
  const isPlainMember = Boolean(
    me && !me.is_owner && flagsToRole(me) === "member",
  );
  const { data: invitations } = useGetV2ListPendingInvitations(
    orgId,
    { include_expired: true },
    {
      query: {
        enabled: isShown && Boolean(me) && !isPlainMember,
        select: okData,
      },
    },
  );
  const { data: plan } = useGetV2GetOrganizationPlan(orgId, {
    query: { enabled: isShown, select: okData },
  });

  if (!org || !me || !members) return {};
  const invited = splitInvitations(invitations ?? []).waiting.length;
  return {
    members:
      invited > 0
        ? `${members.length}, ${invited} invited`
        : `${members.length}`,
    billing: plan && billingAnswer(plan, org.name, isPlainMember),
  };
}

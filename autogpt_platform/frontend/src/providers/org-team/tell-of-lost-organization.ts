import { getV2GetOrganizationDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { ImpersonationState } from "@/lib/impersonation";
import {
  forgetLastOrganization,
  type LastOrganization,
} from "@/services/org-team/last-organization";
import { lostOrganizationReason } from "@/services/org-team/lost-organization";
import { useOrgTeamStore } from "@/services/org-team/store";

interface Args {
  last: LastOrganization;
  /** It was open on this page, not only the last time. */
  wasOpen: boolean;
  /** Nobody has signed out since. */
  isStillWanted: () => boolean;
}

/**
 * Tells somebody that they are no longer in the organization this browser had
 * open. The list of their organizations can't say so: with organizations
 * switched off for an account it leaves out those they are still in. So the
 * server is asked once, naming it. Without an answer nothing is said, and the
 * next page load asks again.
 */
export async function tellOfLostOrganization({
  last,
  wasOpen,
  isStillWanted,
}: Args) {
  // An admin acting as somebody else has their own organization kept here.
  if (ImpersonationState.get()) return;
  // An id without a name can be what an admin had open as somebody else: it
  // can't be told from their own.
  if (last.name === null && isAdmin()) return forgetLastOrganization(last.id);
  const answer = await askWhetherLost(last.id);
  if (answer === "unanswered" || !isStillWanted()) return;
  // They joined it again before the answer came.
  const { orgs } = useOrgTeamStore.getState();
  if (orgs.some(({ id }) => id === last.id)) return;
  forgetLastOrganization(last.id);
  if (answer === "member") return;
  useOrgTeamStore.getState().noteLostOrg({
    name: last.name,
    isDeleted: answer === "deleted",
    wasOpen,
  });
}

function isAdmin() {
  return useAuthStore.getState().user?.role === "admin";
}

async function askWhetherLost(orgID: string) {
  try {
    await getV2GetOrganizationDetails(orgID, getTenantRequestInit(orgID, null));
    return "member" as const;
  } catch (error) {
    if (!(error instanceof ApiError)) return "unanswered" as const;
    const reason = lostOrganizationReason(error.status, error.response);
    if (reason) return reason;
    // Any other refusal comes after the check that they are in it.
    return error.status === 403 ? "member" : "unanswered";
  }
}

import { getV2GetOrganizationDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { ImpersonationState } from "@/lib/impersonation";
import {
  forgetLastOrganization,
  keepForNextLoad,
  type LastOrganization,
} from "@/services/org-team/last-organization";
import { lostOrganizationReason } from "@/services/org-team/lost-organization";
import { useOrgTeamStore } from "@/services/org-team/store";

interface Args {
  last: LastOrganization;
  /** It was open on this page, not only the last time. */
  wasOpen: boolean;
  /** The same person is still signed in. */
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
  const answer = await askWhetherLost(last.id);
  if (!isStillWanted()) return;
  if (answer === "unanswered") return keepForNextLoad(last);
  forgetLastOrganization();
  if (answer === "member") return;
  useOrgTeamStore.getState().noteLostOrg({
    name: last.name,
    isDeleted: answer === "deleted",
    wasOpen,
  });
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

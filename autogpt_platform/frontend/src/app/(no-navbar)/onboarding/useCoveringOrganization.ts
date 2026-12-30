import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useLastKnown } from "@/app/(platform)/PaywallGate/useLastKnown";
import { getTeamPlanRefresh } from "@/app/(platform)/PaywallGate/useWaitingTeamPlan";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect, useState } from "react";
import { useFrozenPerUser } from "./useFrozenPerUser";

const NO_COVER = {
  coveringOrgID: null,
  teamPlanWaiting: false,
  teamPlanOrganizationName: null,
  teamPlanAbout: null,
};

/**
 * The organization whose plan covers the person, opened before the wizard
 * lays out its first step, so someone a company pays for onboards in the
 * company's organization whatever this browser had open, and the team
 * onboarding hires joins it.
 *
 * Read afresh as the wizard mounts (`covering_org_id`, `GET /api/orgs/default`)
 * and only with payments on: an answer read before an invitation was accepted
 * would miss the company. Kept while the wizard stays mounted, so the reads a
 * workspace switch resets don't move it; opening the covering organization is
 * such a switch, and remounts the page, which reads it once more. `hasPayment`
 * is null until the payment setting is known.
 *
 * `teamPlanWaiting`: a team plan is ready for them and starts with the
 * organization they create, which comes before the wizard. It would otherwise
 * ask them to buy a plan of their own first. `teamPlanOrganizationName` is the
 * name that organization has to have, when the plan was set up for one, and
 * `teamPlanAbout` what AutoGPT wrote about the company.
 */
export function useCoveringOrganization(
  userID: string | null,
  hasPayment: boolean | null,
) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const asking = !!hasPayment && !!userID;
  // An answer the read updated after the wizard mounted is fresh, judged by
  // when it was updated. Opening the covering organization switches the
  // workspace, which remounts the page and resets every query, and that reset
  // can land after the remounted page's read has begun, so freshness can't
  // rest on any per-mount flag the reset clears.
  const [mountedAt] = useState(Date.now);
  const query = useGetV2GetPersonalOrganizationContext({
    query: {
      enabled: asking,
      refetchOnMount: "always",
      // A read that fails lays the wizard out as for no cover, the plan step
      // included, rather than hold it through retries.
      retry: false,
      refetchInterval: ({ state }) => getTeamPlanRefresh(state.data),
      select: (res) =>
        res.status === 200
          ? {
              coveringOrgID: res.data.covering_org_id ?? null,
              teamPlanWaiting: res.data.team_plan_waiting,
              teamPlanOrganizationName:
                res.data.team_plan_organization_name ?? null,
              teamPlanAbout: res.data.team_plan_about ?? null,
            }
          : null,
    },
  });
  // The waiting page isn't the wizard: it follows the plan, and once none waits
  // the wizard is laid out from a fresh answer. A look that couldn't be read
  // says nothing of the plan.
  const latest = useLastKnown(query.data, query.data?.teamPlanWaiting !== null);
  const [hasStoppedWaiting, setHasStoppedWaiting] = useState(false);
  const answer = useFrozenPerUser(
    userID && hasStoppedWaiting ? `${userID}:plan-gone` : userID,
    hasPayment !== null &&
      (!asking || query.dataUpdatedAt >= mountedAt || query.isError),
    () => (asking ? (query.data ?? NO_COVER) : NO_COVER),
  );
  const waiting = answer?.teamPlanWaiting ? (latest ?? answer) : null;
  if (waiting && !waiting.teamPlanWaiting && !hasStoppedWaiting) {
    setHasStoppedWaiting(true);
  }
  const coveringOrgID = answer?.coveringOrgID ?? null;
  const isOpen = !!coveringOrgID && activeOrgID === coveringOrgID;
  // Ready once it has been open, whatever opens later.
  const hasOpened = useFrozenPerUser(userID, isOpen, () => true);

  useEffect(() => {
    if (!coveringOrgID) return;
    const store = useOrgTeamStore.getState();
    if (store.activeOrgID !== coveringOrgID) store.setActiveOrg(coveringOrgID);
  }, [coveringOrgID]);

  return {
    isReady: answer !== null && (!coveringOrgID || !!hasOpened),
    coversOpenOrg: isOpen,
    teamPlanWaiting: waiting?.teamPlanWaiting ?? false,
    teamPlanOrganizationName: waiting?.teamPlanOrganizationName ?? null,
    teamPlanAbout: waiting?.teamPlanAbout ?? null,
  };
}

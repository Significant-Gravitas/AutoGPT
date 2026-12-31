import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useLastKnown } from "@/hooks/useLastKnown";
import { getTeamPlanRefresh } from "@/app/(platform)/PaywallGate/useWaitingTeamPlan";
import { useIsAnsweringInvitation } from "@/components/contextual/InvitationSheet/useIsAnsweringInvitation";
import { toWaitingPlan } from "@/components/contextual/StartOrganization/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect, useState } from "react";
import { useFrozenPerUser } from "./useFrozenPerUser";

const NO_COVER = {
  coveringOrgID: null,
  isPlanWaiting: false,
  plan: null,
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
 * `teamPlan`: one is ready for them and starts with the organization they
 * create, which comes before the wizard. It would otherwise ask them to buy a
 * plan of their own first.
 *
 * `decideAgain`: they have just joined an organization from here, whose plan may
 * cover them. What was decided stands until the new answer is there.
 */
export function useCoveringOrganization(
  userID: string | null,
  hasPayment: boolean | null,
) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const asking = !!hasPayment && !!userID;
  const isAnswering = useIsAnsweringInvitation();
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
      refetchInterval: ({ state }) =>
        isAnswering ? false : getTeamPlanRefresh(state.data),
      refetchOnWindowFocus: !isAnswering,
      refetchOnReconnect: !isAnswering,
      select: (res) =>
        res.status === 200
          ? {
              coveringOrgID: res.data.covering_org_id ?? null,
              isPlanWaiting: res.data.team_plan_waiting,
              plan: toWaitingPlan(res.data),
            }
          : null,
    },
  });
  // The waiting page isn't the wizard: it follows the plan, and once none waits
  // the wizard is laid out from a fresh answer. A look that couldn't be read
  // says nothing of the plan. While an invitation is open, the page under it
  // stays, also when a look that began before brings another answer.
  const latest = useLastKnown(
    query.data,
    query.data?.isPlanWaiting !== null && !isAnswering,
  );
  const [round, setRound] = useState(0);
  const [askedAgainAt, setAskedAgainAt] = useState<number | null>(null);
  const answeredAt = Math.max(query.dataUpdatedAt, query.errorUpdatedAt);
  if (askedAgainAt !== null && answeredAt >= askedAgainAt) {
    setAskedAgainAt(null);
    setRound(round + 1);
  }
  const answer = useFrozenPerUser(
    userID && `${userID}:${round}`,
    hasPayment !== null &&
      (!asking || query.dataUpdatedAt >= mountedAt || query.isError),
    () => {
      if (!asking || !query.data) return NO_COVER;
      const { coveringOrgID, isPlanWaiting } = query.data;
      return isPlanWaiting === null && latest
        ? { ...latest, coveringOrgID }
        : query.data;
    },
  );
  const waiting = answer?.isPlanWaiting ? (latest ?? answer) : null;
  if (waiting && !waiting.isPlanWaiting) setRound(round + 1);
  const coveringOrgID = answer?.coveringOrgID ?? null;
  const isOpen = !!coveringOrgID && activeOrgID === coveringOrgID;
  // Ready once it has been open, whatever opens later.
  const hasOpened = useFrozenPerUser(userID, isOpen, () => true);

  useEffect(() => {
    if (!coveringOrgID) return;
    const store = useOrgTeamStore.getState();
    if (store.activeOrgID !== coveringOrgID) store.setActiveOrg(coveringOrgID);
  }, [coveringOrgID]);

  function decideAgain() {
    setAskedAgainAt(Date.now());
    void query.refetch();
  }

  return {
    decideAgain,
    isReady: answer !== null && (!coveringOrgID || !!hasOpened),
    coversOpenOrg: isOpen,
    teamPlan: waiting?.isPlanWaiting ? waiting.plan : null,
  };
}

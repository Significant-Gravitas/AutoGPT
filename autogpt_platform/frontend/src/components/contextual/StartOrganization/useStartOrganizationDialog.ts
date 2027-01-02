import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { getInvitationHref } from "@/components/contextual/InvitationSheet/helpers";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

import { type CreatingState, needsPlan, type WaitingPlan } from "./helpers";
import { useReadPlanAgain } from "./useReadPlanAgain";
import { useWaitingPlan } from "./useWaitingPlan";

type View = "ready" | "plain" | "ask" | "unknown";

interface Sent {
  state: CreatingState;
  view: View | null;
  plan: WaitingPlan | null;
}

interface Args {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function useStartOrganizationDialog({ open, onOpenChange }: Args) {
  const router = useRouter();
  const payment = usePlatformPayment();
  const { isUnknown, isFetching, refetch, isOn, ...waiting } = useWaitingPlan();
  const { readPlanAgain } = useReadPlanAgain("team_plan_ready");
  const { invitations, isLoading: areInvitationsLoading } =
    useWaitingInvitations();
  const [isAsked, setIsAsked] = useState(false);
  // While an organization is being created, its form stays the one that was
  // sent, whatever is read about the plan meanwhile, and also while nobody can
  // tell whether that created it.
  const [sent, setSent] = useState<Sent | null>(null);
  /** The name of the organization whose plan was withdrawn meanwhile. */
  const [withdrawnFor, setWithdrawnFor] = useState<string | null>(null);

  // AutoGPT may have set a plan up, changed it or taken it back since it was
  // last read, so it is asked again before anything says there is none.
  useEffect(() => {
    if (!open || !isOn) return;
    let isCurrent = true;
    void refetch().finally(() => {
      if (isCurrent) setIsAsked(true);
    });
    return () => {
      isCurrent = false;
      setIsAsked(false);
      setWithdrawnFor(null);
      setSent((last) => (last?.state === "sending" ? last : null));
    };
  }, [open, isOn, refetch]);

  const isBusy = sent?.state === "sending";
  const plan = sent ? sent.plan : waiting.plan;

  function currentView(): View | null {
    if (!isOn) return null;
    if (sent) return sent.view;
    if (withdrawnFor !== null) return "ask";
    if (!payment.isResolved) return null;
    const isPlanNeeded = needsPlan(payment);
    if (plan || !isPlanNeeded) {
      // A waiting invitation comes before any form, so it has to be known. One
      // that can't be read holds nobody up.
      if (areInvitationsLoading) return null;
      return isPlanNeeded ? "ready" : "plain";
    }
    if (!isAsked) return null;
    return isUnknown ? "unknown" : "ask";
  }

  // Closing, the dialog keeps what it last showed.
  const view = open ? currentView() : null;
  const [shown, setShown] = useState<View | null>(null);
  if (view !== null && shown !== view) setShown(view);

  function handleCreating(state: CreatingState) {
    setSent(state && { state, plan, view });
  }

  // Before the organization opens: what holds the dialog open, such as Home's
  // address, can outlast the page that is left.
  function handleCreated() {
    onOpenChange(false);
  }

  function handleClose() {
    if (!isBusy) onOpenChange(false);
  }

  function handleViewInvitation(invitation: UserInvitationResponse) {
    if (isBusy) return;
    onOpenChange(false);
    router.push(getInvitationHref(invitation.id));
  }

  return {
    isOpen: view !== null,
    view: view ?? shown,
    plan,
    isLoadingPlan: !isAsked && plan?.terms === null,
    invitations,
    isWithdrawn: withdrawnFor !== null,
    typedName: withdrawnFor ?? "",
    isCheckingAgain: isFetching,
    isBusy,
    handleCreating,
    handleCheckAgain: () => void refetch(),
    readPlanAgain,
    handleWithdrawn: setWithdrawnFor,
    handleCreated,
    handleClose,
    handleViewInvitation,
  };
}

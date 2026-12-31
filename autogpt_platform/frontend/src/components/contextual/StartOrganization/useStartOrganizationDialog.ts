import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { getInvitationHref } from "@/components/contextual/InvitationSheet/helpers";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

import { useWaitingPlan, type WaitingPlan } from "./useWaitingPlan";

type Refusal = { kind: "no-plan"; name: string } | { kind: "changed" };

interface Args {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function useStartOrganizationDialog({ open, onOpenChange }: Args) {
  const router = useRouter();
  const payment = usePlatformPayment();
  const { plan, isUnknown, isFetching, refetch, isOn } = useWaitingPlan();
  const { invitations, isLoading: areInvitationsLoading } =
    useWaitingInvitations();
  const [isAsked, setIsAsked] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [refusal, setRefusal] = useState<Refusal | null>(null);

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
      setRefusal(null);
    };
  }, [open, isOn, refetch]);

  function currentView() {
    if (!isOn) return null;
    if (refusal?.kind === "changed") return "changed";
    if (refusal?.kind === "no-plan") return "ask";
    if (!payment.isResolved) return null;
    // Not known counts as on: nothing is then created without its plan.
    const needsPlan = payment.isPaymentEnabled || payment.isError;
    if (plan || !needsPlan) {
      // A waiting invitation comes before any form, so it has to be known. One
      // that can't be read holds nobody up.
      if (areInvitationsLoading) return null;
      return needsPlan ? "ready" : "plain";
    }
    if (!isAsked) return null;
    return isUnknown ? "unknown" : "ask";
  }

  // Closing, the dialog keeps what it last showed.
  const view = open ? currentView() : null;
  const [shown, setShown] = useState<ReturnType<typeof currentView>>(null);
  if (view !== null && shown !== view) setShown(view);

  /** Answers whether the plan explains it. If the same one still waits, or that
   * can't be read, the server's own reason is all there is to say. */
  async function handlePlanRefused(name: string) {
    const { data, isError } = await refetch();
    if (isError || !data?.isKnown) return false;
    if (data.plan && isSamePlan(data.plan, plan)) return false;
    setRefusal(data.plan ? { kind: "changed" } : { kind: "no-plan", name });
    return true;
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
    isRefused: refusal?.kind === "no-plan",
    typedName: refusal?.kind === "no-plan" ? refusal.name : "",
    isCheckingAgain: isFetching,
    setIsBusy,
    handleCheckAgain: () => void refetch(),
    handlePlanRefused,
    handleClose,
    handleViewInvitation,
  };
}

function isSamePlan(now: WaitingPlan, before: WaitingPlan | null) {
  return JSON.stringify(now) === JSON.stringify(before);
}

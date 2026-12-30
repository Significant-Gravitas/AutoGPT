import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { getInvitationHref } from "@/components/contextual/InvitationSheet/helpers";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

import { useWaitingPlan } from "./useWaitingPlan";

type Refusal = { kind: "no-plan"; name: string } | { kind: "changed" };

interface Args {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function useStartOrganizationDialog({ open, onOpenChange }: Args) {
  const router = useRouter();
  const { isPaymentEnabled, isResolved: isPaymentKnown } = usePlatformPayment();
  const { plan, refetch } = useWaitingPlan();
  const { invitations } = useWaitingInvitations();
  const [isAsked, setIsAsked] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [refusal, setRefusal] = useState<Refusal | null>(null);

  // AutoGPT may have set a plan up, changed it or taken it back since it was
  // last read, so it is asked again before anything says there is none.
  useEffect(() => {
    if (!open) return;
    let isCurrent = true;
    void refetch().finally(() => {
      if (isCurrent) setIsAsked(true);
    });
    return () => {
      isCurrent = false;
      setIsAsked(false);
      setRefusal(null);
    };
  }, [open, refetch]);

  function currentView() {
    if (refusal?.kind === "changed") return "changed";
    if (refusal?.kind === "no-plan") return "ask";
    if (!isPaymentKnown) return null;
    if (!isPaymentEnabled) return "plain";
    if (plan) return "ready";
    return isAsked ? "ask" : null;
  }

  // Closing, the dialog keeps what it last showed.
  const view = open ? currentView() : null;
  const [shown, setShown] = useState<ReturnType<typeof currentView>>(null);
  if (view !== null && shown !== view) setShown(view);

  async function handlePlanRefused(name: string) {
    const { data } = await refetch();
    setRefusal(data ? { kind: "changed" } : { kind: "no-plan", name });
  }

  function handleClose() {
    if (!isBusy) onOpenChange(false);
  }

  function handleViewInvitation(invitation: UserInvitationResponse) {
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
    setIsBusy,
    handlePlanRefused,
    handleClose,
    handleViewInvitation,
  };
}

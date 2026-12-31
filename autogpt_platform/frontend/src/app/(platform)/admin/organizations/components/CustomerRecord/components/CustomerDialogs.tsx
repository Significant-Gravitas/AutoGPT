"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { useState } from "react";
import { AddCreditsDialog } from "../../AddCreditsDialog/AddCreditsDialog";
import { CancelPlanDialog } from "../../PlanDialogs/CancelPlanDialog";
import { ChangePlanDialog } from "../../PlanDialogs/ChangePlanDialog";
import { getRenewedEnd } from "../../PlanDialogs/helpers";
import { RenewDialog } from "../../PlanDialogs/RenewDialog";
import { TakeBackDialog } from "../../TakeBackDialog/TakeBackDialog";
import { TurnOffDialog } from "../../TurnOffDialog/TurnOffDialog";

export type CustomerJob =
  | "change-plan"
  | "renew"
  | "add-credits"
  | "cancel-plan"
  | "take-back"
  | "turn-off";

interface Props {
  org: OrgPlanSummary;
  job: CustomerJob;
  setups: PendingCustomerSetup[] | undefined;
  invoice?: string;
  onJob: (job: CustomerJob) => void;
  onClose: () => void;
}

export function CustomerDialogs({
  org,
  job,
  setups,
  invoice,
  onJob,
  onClose,
}: Props) {
  const { plan } = org;
  // As it was when the dialog opened: a renewal whose answer was lost may have
  // moved the last day since, and the dialog still has to say so.
  const [endsAt] = useState(() => getRenewedEnd(plan));
  const props = { org, onClose };
  if (job === "add-credits") return <AddCreditsDialog {...props} />;
  if (job === "turn-off") return <TurnOffDialog {...props} />;
  if (job === "cancel-plan" && plan) {
    return <CancelPlanDialog {...props} plan={plan} />;
  }
  if (job === "take-back" && plan) {
    return (
      <TakeBackDialog
        {...props}
        plan={plan}
        setups={setups}
        invoice={invoice}
      />
    );
  }
  if (job === "renew" && plan && endsAt) {
    return (
      <RenewDialog
        {...props}
        plan={plan}
        endsAt={endsAt}
        onOpenPlan={() => onJob("change-plan")}
      />
    );
  }
  if (job === "change-plan") {
    return (
      <ChangePlanDialog {...props} onCancelPlan={() => onJob("cancel-plan")} />
    );
  }
  return null;
}

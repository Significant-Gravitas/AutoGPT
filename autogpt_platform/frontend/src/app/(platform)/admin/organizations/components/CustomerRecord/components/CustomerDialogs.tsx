"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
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
  const endsAt = getRenewedEnd(plan);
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
  return (
    <ChangePlanDialog {...props} onCancelPlan={() => onJob("cancel-plan")} />
  );
}

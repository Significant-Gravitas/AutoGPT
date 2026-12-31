"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Text } from "@/components/atoms/Text/Text";
import { CustomerPanel } from "../CustomerPanel";
import { BuyerStep } from "./components/BuyerStep";
import { PlanStep } from "./components/PlanStep";
import { ReviewStep } from "./components/ReviewStep";
import { StepCard } from "./components/StepCard";
import { describeBuyer, describePurchase } from "./helpers";
import type { Step } from "./refusals";
import { useSetUpCustomer } from "./useSetUpCustomer";

const STEPS: Step[] = ["buyer", "plan", "review"];

interface Props {
  setups: PendingCustomerSetup[];
  initialEmail?: string;
  onSaved: (
    email: string,
    result: CustomerSetupResult,
    terms: ChangedCustomerSetup,
  ) => void;
  onShowSetup: (setupID: string) => void;
  onClose: () => void;
}

/** Setting a customer up in three steps. Nothing is saved until the last. */
export function SetUpCustomer({
  setups,
  initialEmail,
  onSaved,
  onShowSetup,
  onClose,
}: Props) {
  const customer = useSetUpCustomer({ setups, initialEmail, onSaved });
  const { check, form, step } = customer;

  function getState(of: Step) {
    if (of === step) return "open";
    return STEPS.indexOf(of) < STEPS.indexOf(step) ? "done" : "to-do";
  }

  return (
    <CustomerPanel
      title="Set up a customer"
      subtitle={
        <Text variant="body" tone="secondary">
          Nothing is saved until the last step.
        </Text>
      }
      isWide
      onClose={() => {
        if (!customer.isSending) onClose();
      }}
    >
      <div className="flex flex-col gap-3">
        <StepCard
          takesFocus={customer.hasMoved && !customer.refusal}
          number={1}
          title="Buyer"
          state={getState("buyer")}
          summary={describeBuyer(
            check.checked ?? "",
            customer.account,
            customer.serverAccount,
          )}
          disabled={customer.isSending}
          onChange={() => customer.goTo("buyer")}
        >
          <BuyerStep customer={customer} onShowSetup={onShowSetup} />
        </StepCard>
        <StepCard
          takesFocus={customer.hasMoved && !customer.refusal}
          number={2}
          title="Plan"
          state={getState("plan")}
          summary={describePurchase(form)}
          disabled={customer.isSending}
          onChange={() => customer.goTo("plan")}
        >
          <PlanStep customer={customer} />
        </StepCard>
        <StepCard
          takesFocus={customer.hasMoved && !customer.refusal}
          number={3}
          title="Review"
          state={getState("review")}
          onChange={() => customer.goTo("review")}
        >
          <ReviewStep customer={customer} />
        </StepCard>
      </div>
    </CustomerPanel>
  );
}

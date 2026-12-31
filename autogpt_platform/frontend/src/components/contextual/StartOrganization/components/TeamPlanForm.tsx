import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { createLabel, type WaitingPlan } from "../helpers";
import { useNewOrganization } from "../useNewOrganization";
import { useTeamPlanRefusal } from "../useTeamPlanRefusal";
import { OrganizationFields } from "./OrganizationFields";
import { PinnedFoot } from "./PinnedFoot";
import { PlanFacts } from "./PlanFacts";

interface Props {
  plan: WaitingPlan;
  onBusyChange: (isBusy: boolean) => void;
}

/**
 * The same form as the dialog's, for the buyer's first page and the paywall,
 * which show it as long as the plan waits.
 */
export function TeamPlanForm({ plan: latestPlan, onBusyChange }: Props) {
  const refusal = useTeamPlanRefusal();
  // While an organization is being created, its form stays the one that was
  // sent, whatever is read about the plan meanwhile.
  const [sentPlan, setSentPlan] = useState<WaitingPlan | null>(null);
  const plan = sentPlan ?? latestPlan;

  function handleBusyChange(isBusy: boolean) {
    setSentPlan(isBusy ? plan : null);
    if (isBusy) refusal.forget();
    onBusyChange(isBusy);
  }

  return (
    <Form
      // A plan for another name is another form.
      key={plan.name}
      plan={plan}
      refusal={refusal}
      onBusyChange={handleBusyChange}
    />
  );
}

interface FormProps extends Props {
  refusal: ReturnType<typeof useTeamPlanRefusal>;
}

function Form({ plan, refusal, onBusyChange }: FormProps) {
  const organization = useNewOrganization({
    lockedName: plan.name,
    about: plan.about,
    isForPlan: true,
    errors: refusal.errors,
    onPlanRefused: refusal.handlePlanRefused,
    onFailed: refusal.showFailure,
    onBusyChange,
  });
  const { isCreating, lockedName, name } = organization;

  return (
    <form
      noValidate
      className="flex w-full flex-col gap-2 text-left"
      onChange={refusal.forget}
      onSubmit={organization.handleSubmit}
    >
      <div className="flex flex-col gap-5">
        <PlanFacts terms={plan.terms} isLoading={false} hasCredits />
        <OrganizationFields organization={organization} />
      </div>
      <PinnedFoot>
        <div className="flex flex-col gap-3 pt-3 pb-2">
          <Button type="submit" className="w-full" loading={isCreating}>
            {createLabel(lockedName ?? name)}
          </Button>
          {lockedName ? null : (
            <Text variant="small" tone="muted" className="text-center">
              You can rename it later.
            </Text>
          )}
        </div>
      </PinnedFoot>
    </form>
  );
}

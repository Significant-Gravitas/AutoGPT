import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { createLabel, type WaitingPlan } from "../helpers";
import { useNewOrganization } from "../useNewOrganization";
import { useTeamPlanRefusal } from "../useTeamPlanRefusal";
import { OrganizationFields } from "./OrganizationFields";
import { PinnedFoot } from "./PinnedFoot";
import { PlanChangedNote } from "./PlanChangedNote";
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
  // While an organization is being created, its form stays the one that was
  // sent, whatever is read about the plan meanwhile.
  const [sentPlan, setSentPlan] = useState<WaitingPlan | null>(null);
  const plan = sentPlan ?? latestPlan;
  const { readPlanAgain } = useTeamPlanRefusal();
  const organization = useNewOrganization({
    plan,
    readPlanAgain,
    onBusyChange: handleBusyChange,
  });
  const { isCreating, lockedName, name, planBefore } = organization;

  function handleBusyChange(isBusy: boolean) {
    setSentPlan(isBusy ? plan : null);
    onBusyChange(isBusy);
  }

  return (
    <form
      noValidate
      className="flex w-full flex-col gap-2 text-left"
      onChange={organization.handleChange}
      onSubmit={organization.handleSubmit}
    >
      <div className="flex flex-col gap-5">
        <PlanFacts
          terms={plan.terms}
          before={planBefore?.terms}
          isLoading={false}
          hasCredits
        />
        <OrganizationFields organization={organization} />
      </div>
      <PinnedFoot>
        <div className="flex flex-col gap-3 pt-3 pb-2">
          {planBefore ? <PlanChangedNote /> : null}
          <Button type="submit" className="w-full" loading={isCreating}>
            {createLabel(name)}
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

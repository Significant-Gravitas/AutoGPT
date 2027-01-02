import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { toast } from "@/components/molecules/Toast/use-toast";

import {
  createLabel,
  type CreatingState,
  type OrganizationDraft,
  PLAN_WITHDRAWN,
  type WaitingPlan,
} from "../helpers";
import { useNewOrganization } from "../useNewOrganization";
import { useReadPlanAgain } from "../useReadPlanAgain";
import { OrganizationFields } from "./OrganizationFields";
import { PinnedFoot } from "./PinnedFoot";
import { PlanFacts } from "./PlanFacts";
import { PlanNote } from "./PlanNote";

// The only trace left of what they tried.
const READING_TIME_MS = 15_000;

interface Props {
  plan: WaitingPlan;
  draft?: OrganizationDraft | null;
  onDraft?: (draft: OrganizationDraft) => void;
  onCreating: (state: CreatingState) => void;
  /** Something else may take its place at any moment. */
  isDisabled: boolean;
}

/**
 * The same form as the dialog's, for the buyer's first page and the paywall,
 * which show it as long as the plan waits. With the plan its form goes too, so
 * a message says why.
 */
export function TeamPlanForm({
  plan,
  draft,
  onDraft,
  onCreating,
  isDisabled,
}: Props) {
  const { readPlanAgain } = useReadPlanAgain("team_plan_waiting");
  const organization = useNewOrganization({
    plan,
    readPlanAgain,
    onWithdrawn: handleWithdrawn,
    draft,
    onDraft,
    onCreating,
  });
  const { isCreating, lockedName, name, notice, planBefore } = organization;

  function handleWithdrawn() {
    toast({
      title: PLAN_WITHDRAWN,
      variant: "destructive",
      duration: READING_TIME_MS,
    });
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
          {notice ? <PlanNote notice={notice} /> : null}
          <Button
            type="submit"
            className="w-full"
            loading={isCreating}
            disabled={isDisabled}
          >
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

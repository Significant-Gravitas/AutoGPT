import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { InvitationList } from "@/components/contextual/InvitationSheet/components/InvitationList";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { createLabel, type CreatingState, type WaitingPlan } from "../helpers";
import { useNewOrganization } from "../useNewOrganization";
import type { PlanAnswer } from "../useReadPlanAgain";
import { OrganizationFields } from "./OrganizationFields";
import { PinnedFoot } from "./PinnedFoot";
import { PlanFacts } from "./PlanFacts";
import { PlanNote } from "./PlanNote";

interface Props {
  /** Null on a server without payments, where an organization needs none. */
  plan: WaitingPlan | null;
  isLoadingPlan: boolean;
  invitations: UserInvitationResponse[];
  onViewInvitation: (invitation: UserInvitationResponse) => void;
  onCreating: (state: CreatingState) => void;
  readPlanAgain: () => Promise<PlanAnswer | undefined>;
  onWithdrawn: (name: string) => void;
  onCreated: () => void;
  onNotNow: () => void;
}

export function NewOrganizationForm({
  plan,
  isLoadingPlan,
  invitations,
  onViewInvitation,
  onCreating,
  readPlanAgain,
  onWithdrawn,
  onCreated,
  onNotNow,
}: Props) {
  const organization = useNewOrganization({
    plan,
    readPlanAgain,
    onWithdrawn,
    onCreating,
    onCreated,
  });
  const { isCreating, name, notice, planBefore } = organization;

  return (
    <form
      noValidate
      onChange={organization.handleChange}
      onSubmit={organization.handleSubmit}
    >
      <div className="flex flex-col gap-5">
        {invitations.length > 0 ? (
          <div className="flex flex-col gap-4">
            <InvitationList
              invitations={invitations}
              onPick={onViewInvitation}
              isAside
              isDisabled={isCreating}
            />
            <Text variant="small" tone="muted" className="-mb-2">
              Or start your own
            </Text>
          </div>
        ) : null}
        {plan ? (
          <PlanFacts
            terms={plan.terms}
            before={planBefore?.terms}
            isLoading={isLoadingPlan}
          />
        ) : null}
        <OrganizationFields
          organization={organization}
          hint="You can rename it later."
        />
      </div>
      <PinnedFoot>
        {notice ? (
          <div className="pt-3">
            <PlanNote notice={notice} />
          </div>
        ) : null}
        <Dialog.Footer>
          <Button
            type="button"
            variant="secondary"
            disabled={isCreating}
            onClick={onNotNow}
          >
            {plan ? "Not now" : "Cancel"}
          </Button>
          <Button type="submit" loading={isCreating} disabled={isLoadingPlan}>
            {createLabel(name)}
          </Button>
        </Dialog.Footer>
      </PinnedFoot>
    </form>
  );
}

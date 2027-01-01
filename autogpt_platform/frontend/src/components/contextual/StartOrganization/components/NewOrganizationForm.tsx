import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { InvitationList } from "@/components/contextual/InvitationSheet/components/InvitationList";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { createLabel, type WaitingPlan } from "../helpers";
import { useNewOrganization } from "../useNewOrganization";
import { OrganizationFields } from "./OrganizationFields";
import { PinnedFoot } from "./PinnedFoot";
import { PlanChangedNote } from "./PlanChangedNote";
import { PlanFacts } from "./PlanFacts";

interface Props {
  /** Null on a server without payments, where an organization needs none. */
  plan: WaitingPlan | null;
  isLoadingPlan: boolean;
  invitations: UserInvitationResponse[];
  onViewInvitation: (invitation: UserInvitationResponse) => void;
  onBusyChange: (isBusy: boolean) => void;
  readPlanAgain: (name: string) => Promise<WaitingPlan | null | undefined>;
  onCreated: () => void;
  onNotNow: () => void;
}

export function NewOrganizationForm({
  plan,
  isLoadingPlan,
  invitations,
  onViewInvitation,
  onBusyChange,
  readPlanAgain,
  onCreated,
  onNotNow,
}: Props) {
  const organization = useNewOrganization({
    plan,
    readPlanAgain,
    onBusyChange,
    onCreated,
  });
  const { isCreating, name, planBefore } = organization;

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
        {planBefore ? (
          <div className="pt-3">
            <PlanChangedNote />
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

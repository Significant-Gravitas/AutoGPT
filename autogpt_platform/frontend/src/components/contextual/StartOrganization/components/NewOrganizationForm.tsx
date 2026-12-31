import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { InvitationList } from "@/components/contextual/InvitationSheet/components/InvitationList";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { createLabel } from "../helpers";
import { useNewOrganization } from "../useNewOrganization";
import type { WaitingPlan } from "../useWaitingPlan";
import { OrganizationFields } from "./OrganizationFields";
import { PinnedFoot } from "./PinnedFoot";
import { PlanFacts } from "./PlanFacts";

interface Props {
  /** Null on a server without payments, where an organization needs none. */
  plan: WaitingPlan | null;
  isLoadingPlan: boolean;
  invitations: UserInvitationResponse[];
  onViewInvitation: (invitation: UserInvitationResponse) => void;
  onBusyChange: (isBusy: boolean) => void;
  onPlanRefused: (name: string) => Promise<boolean>;
  onCreated: () => void;
  onNotNow: () => void;
}

export function NewOrganizationForm({
  plan,
  isLoadingPlan,
  invitations,
  onViewInvitation,
  onBusyChange,
  onPlanRefused,
  onCreated,
  onNotNow,
}: Props) {
  const organization = useNewOrganization({
    lockedName: plan?.name ?? null,
    about: plan?.about ?? null,
    isForPlan: plan !== null,
    onPlanRefused,
    onBusyChange,
    onCreated,
  });
  const { isCreating, lockedName, name } = organization;

  return (
    <form noValidate onSubmit={organization.handleSubmit}>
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
          <PlanFacts terms={plan.terms} isLoading={isLoadingPlan} />
        ) : null}
        <OrganizationFields
          organization={organization}
          hint="You can rename it later."
        />
      </div>
      <PinnedFoot>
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
            {createLabel(lockedName ?? name)}
          </Button>
        </Dialog.Footer>
      </PinnedFoot>
    </form>
  );
}

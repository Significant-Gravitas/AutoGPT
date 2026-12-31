import { Mail01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { hasPlanEnded } from "@/services/org-team/plan-status";

import { AskOwnerDialog } from "./components/AskOwnerDialog";
import { LOOKS, type PlanContactLook } from "./looks";
import { firstName } from "./message";
import { displayName } from "./owner-message";
import { useAskOwner } from "./useAskOwner";

interface Props {
  organizationID?: string | null;
  look?: PlanContactLook;
}

export function AskOwner({ organizationID, look = "button" }: Props) {
  const {
    plan,
    orgName,
    viewer,
    recipients,
    isNobodyReachable,
    isAsking,
    askOwner,
    stopAsking,
  } = useAskOwner(organizationID);
  if (!plan || isNobodyReachable) return null;

  const name = recipients[0]
    ? displayName(recipients[0])
    : firstName(plan.owner_name);
  // On Billing's buttons alone an address stands in for a name.
  const isOnBilling = look === "button" || look === "prominent";
  const owner = !isOnBilling && name.includes("@") ? "the owner" : name;
  if (!owner) return null;
  const { hasIcon, ...style } = LOOKS[look];
  return (
    <>
      <Button
        {...style}
        type="button"
        leadingIcon={hasIcon ? Mail01Icon : undefined}
        onClick={askOwner}
      >
        {hasPlanEnded(plan) ? `Ask ${owner} to renew` : `Ask ${owner}`}
      </Button>
      {recipients.length > 0 ? (
        <AskOwnerDialog
          isOpen={isAsking}
          plan={plan}
          orgName={orgName}
          recipients={recipients}
          sender={viewer}
          onClose={stopAsking}
        />
      ) : null}
    </>
  );
}

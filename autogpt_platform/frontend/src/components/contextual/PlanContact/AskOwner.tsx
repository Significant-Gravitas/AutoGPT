import { Mail01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { hasPlanEnded } from "@/services/org-team/plan-status";

import { AskOwnerDialog } from "./components/AskOwnerDialog";
import { LOOKS, type PlanContactLook } from "./looks";
import { nameOnRecord } from "./message";
import { askedAs, THE_OWNER } from "./owner-message";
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
  if (!recipients[0] && !plan.owner_name) return null;

  const owner = recipients[0]
    ? askedAs(recipients[0])
    : nameOnRecord(plan.owner_name) || THE_OWNER;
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

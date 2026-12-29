import { Mail01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";

import { AskOwnerDialog } from "./components/AskOwnerDialog";
import { firstName } from "./message";
import { displayName, hasPlanEnded } from "./owner-message";
import { useAskOwner } from "./useAskOwner";

interface Props {
  // In the card of a plan that has stopped, where it is the one thing to do.
  isProminent?: boolean;
}

export function AskOwner({ isProminent = false }: Props) {
  const {
    plan,
    orgName,
    viewer,
    recipients,
    isNobodyReachable,
    isAsking,
    askOwner,
    stopAsking,
  } = useAskOwner();
  if (!plan || isNobodyReachable) return null;

  const owner = recipients[0]
    ? displayName(recipients[0])
    : firstName(plan.owner_name);
  if (!owner) return null;
  return (
    <>
      <Button
        variant={isProminent ? "primary" : "secondary"}
        size="small"
        leadingIcon={Mail01Icon}
        className={isProminent ? "max-sm:w-full" : "shrink-0"}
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

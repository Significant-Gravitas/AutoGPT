import { Mail01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { hasPlanEnded } from "@/services/org-team/plan-status";

import { AskOwnerDialog } from "./components/AskOwnerDialog";
import { nameOnRecord } from "./message";
import { askedAs } from "./owner-message";
import { useAskOwner } from "./useAskOwner";

interface Props {
  organizationID?: string | null;
  // Prominent in the card of a plan that has stopped, where it is the one
  // thing to do; a link at the end of a sentence.
  look?: "button" | "prominent" | "link";
}

const LOOKS = {
  button: { variant: "secondary", size: "small", className: "shrink-0" },
  prominent: { variant: "primary", size: "small", className: "max-sm:w-full" },
  link: { variant: "link", size: "inline-xs", className: "whitespace-nowrap" },
} as const;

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
    : nameOnRecord(plan.owner_name) || "the owner";
  return (
    <>
      <Button
        {...LOOKS[look]}
        leadingIcon={look === "link" ? undefined : Mail01Icon}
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

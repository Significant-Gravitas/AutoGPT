import { Mail01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { hasPlanEnded } from "@/services/org-team/plan-status";

import { AskOwnerDialog } from "./components/AskOwnerDialog";
import { firstName } from "./message";
import { displayName } from "./owner-message";
import { useAskOwner } from "./useAskOwner";

interface Props {
  organizationID?: string | null;
  // A link at the end of a sentence, quieter where the sentence is small print.
  look?: "button" | "link" | "quiet-link";
}

const LOOKS = {
  button: { variant: "secondary", size: "small" },
  link: { variant: "link", size: "inline-xs", className: "whitespace-nowrap" },
  "quiet-link": {
    variant: "link-quiet",
    size: "inline-xs",
    className: "whitespace-nowrap",
  },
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

  const name = recipients[0]
    ? displayName(recipients[0])
    : firstName(plan.owner_name);
  // An address in place of a name is too long for a link.
  const isLink = look === "link" || look === "quiet-link";
  const owner = isLink && name.includes("@") ? "the owner" : name;
  if (!owner) return null;
  return (
    <>
      <Button
        {...LOOKS[look]}
        leadingIcon={isLink ? undefined : Mail01Icon}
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

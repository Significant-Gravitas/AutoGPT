import { Mail01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import type { EmailNeed } from "./autogpt-message";
import { EmailAutoGPTDialog } from "./components/EmailAutoGPTDialog";
import { emailButton } from "./email-button";
import { LOOKS, type PlanContactLook } from "./looks";
import { usePlanWriter } from "./usePlanWriter";

interface Props {
  organizationID?: string | null;
  look: PlanContactLook;
}

// For those who can renew an organization's plan: a written email to AutoGPT
// about it, opened where they are.
export function EmailAutoGPT({ organizationID, look }: Props) {
  const { plan, orgName } = useOrgPlan(organizationID);
  const [need, setNeed] = useState<EmailNeed | null>(null);
  const { isReady, ...writer } = usePlanWriter({
    plan,
    organizationID,
    isWriting: need !== null,
  });
  if (!plan) return null;

  const email = emailButton(plan);
  // Access to the balance can go while the email is open.
  const isTopicOffered = need !== "credits" || writer.canSeeBalance;
  const { hasIcon, ...style } = LOOKS[look];
  return (
    <>
      <Button
        {...style}
        type="button"
        leadingIcon={hasIcon ? Mail01Icon : undefined}
        onClick={() => setNeed(email.need)}
      >
        {email.label}
      </Button>
      <EmailAutoGPTDialog
        need={isReady && isTopicOffered ? need : null}
        seatCount={null}
        plan={plan}
        orgName={orgName}
        {...writer}
        onNeedChange={setNeed}
        onClose={() => setNeed(null)}
      />
    </>
  );
}

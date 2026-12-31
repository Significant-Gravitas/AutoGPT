import { useState } from "react";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Button } from "@/components/atoms/Button/Button";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { AskOwner } from "@/components/contextual/PlanContact/AskOwner";
import type { EmailNeed } from "@/components/contextual/PlanContact/autogpt-message";
import { EmailAutoGPTDialog } from "@/components/contextual/PlanContact/components/EmailAutoGPTDialog";
import { emailButton } from "@/components/contextual/PlanContact/email-button";
import { usePlanWriter } from "@/components/contextual/PlanContact/usePlanWriter";

interface Props {
  plan: OrgPlanResponse;
  organizationID?: string | null;
}

// The reader's own fix: a written email to AutoGPT for those who can renew the
// plan, and to its owner for everyone else.
export function PlanLink({ plan, organizationID }: Props) {
  if (plan.can_renew)
    return <EmailLink plan={plan} organizationID={organizationID} />;
  return <AskOwner organizationID={organizationID} look="link" />;
}

function EmailLink({ plan, organizationID }: Props) {
  const { orgName } = useOrgPlan(organizationID);
  const [need, setNeed] = useState<EmailNeed | null>(null);
  const { isReady, ...writer } = usePlanWriter({
    plan,
    organizationID,
    isWriting: need !== null,
  });
  const email = emailButton(plan);
  // Access to the balance can go while the email is open.
  const isTopicOffered = need !== "credits" || writer.canSeeBalance;
  return (
    <>
      <Button
        variant="link"
        size="inline-xs"
        className="whitespace-nowrap"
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
        isAway
        onNeedChange={setNeed}
        onClose={() => setNeed(null)}
      />
    </>
  );
}

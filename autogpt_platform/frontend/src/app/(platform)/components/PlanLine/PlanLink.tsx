import { useState } from "react";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Button } from "@/components/atoms/Button/Button";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { AskOwner } from "../../settings/billing/components/PlanContact/AskOwner";
import type { EmailNeed } from "../../settings/billing/components/PlanContact/autogpt-message";
import { EmailAutoGPTDialog } from "../../settings/billing/components/PlanContact/components/EmailAutoGPTDialog";
import { emailButton } from "../../settings/billing/components/PlanContact/email-button";
import { usePlanWriter } from "../../settings/billing/components/PlanContact/usePlanWriter";

interface Props {
  plan: OrgPlanResponse;
  organizationID?: string | null;
  // Not underlined, where it stands apart from the sentence.
  isQuiet?: boolean;
}

// The reader's own fix: a written email to AutoGPT for those who can renew the
// plan, and to its owner for everyone else.
export function PlanLink({ isQuiet = false, ...plan }: Props) {
  if (plan.plan.can_renew) return <EmailLink {...plan} isQuiet={isQuiet} />;
  return (
    <AskOwner
      organizationID={plan.organizationID}
      look={isQuiet ? "quiet-link" : "link"}
    />
  );
}

function EmailLink({ plan, organizationID, isQuiet }: Props) {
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
        variant={isQuiet ? "link-quiet" : "link"}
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

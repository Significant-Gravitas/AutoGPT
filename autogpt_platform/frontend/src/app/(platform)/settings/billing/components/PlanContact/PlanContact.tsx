"use client";

import { Mail01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { hasStopped } from "@/services/org-team/plan-status";

import { AskOwner } from "@/components/contextual/PlanContact/AskOwner";
import { EmailAutoGPTDialog } from "@/components/contextual/PlanContact/components/EmailAutoGPTDialog";
import {
  emailButton,
  needsAttention,
} from "@/components/contextual/PlanContact/email-button";
import { usePlanContact } from "./usePlanContact";

interface Props {
  isPlanCardShown: boolean;
}

// Whom to write to about a team organization's plan, with the message already
// written: AutoGPT for those who can renew it, its owner for everyone else. The
// button that renews a plan is in its card.
export function PlanContact({ isPlanCardShown }: Props) {
  const {
    plan,
    isEmailReady,
    orgName,
    writer,
    need,
    seatCount,
    openEmail,
    closeEmail,
  } = usePlanContact();

  if (!plan || plan.state === "not_required") return null;
  if (!plan.can_renew) return hasStopped(plan) ? null : <AskOwner />;
  if (!isEmailReady) return null;

  const { label, need: usualNeed } = emailButton(plan);
  const { credits } = writer;
  // An empty balance decides only for the button that says nothing of its own.
  const isOutOfCredits =
    !needsAttention(plan) && credits !== null && credits.balanceCents <= 0;
  return (
    <>
      {needsAttention(plan) && isPlanCardShown ? null : (
        <Button
          variant="secondary"
          size="small"
          leadingIcon={Mail01Icon}
          className="shrink-0"
          onClick={() => openEmail(isOutOfCredits ? "credits" : usualNeed)}
        >
          {label}
        </Button>
      )}
      <EmailAutoGPTDialog
        need={need}
        seatCount={seatCount}
        plan={plan}
        orgName={orgName}
        isOnBilling
        {...writer}
        onNeedChange={openEmail}
        onClose={closeEmail}
      />
    </>
  );
}

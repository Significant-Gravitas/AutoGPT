"use client";

import { Mail01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";

import { AskOwnerDialog } from "./components/AskOwnerDialog";
import { EmailAutoGPTDialog } from "./components/EmailAutoGPTDialog";
import { emailButton, needsAttention } from "./email-button";
import { displayName, hasPlanEnded } from "./owner-message";
import { usePlanContact } from "./usePlanContact";

// Whom to write to about a team organization's plan, with the message already
// written: AutoGPT for those who can renew it, its owner for everyone else. The
// button that renews a plan is in its card.
export function PlanContact() {
  const {
    plan,
    orgName,
    memberCount,
    viewer,
    canSeeBalance,
    credits,
    recipients,
    need,
    seatCount,
    openEmail,
    closeEmail,
    isAsking,
    setIsAsking,
  } = usePlanContact();

  if (!plan) return null;

  if (plan.can_renew) {
    const { label, need: usualNeed } = emailButton(plan);
    const isOutOfCredits = credits !== null && credits.balanceCents <= 0;
    return (
      <>
        {needsAttention(plan) ? null : (
          <ContactButton
            label={label}
            onClick={() => openEmail(isOutOfCredits ? "credits" : usualNeed)}
          />
        )}
        <EmailAutoGPTDialog
          need={need}
          seatCount={seatCount}
          plan={plan}
          orgName={orgName}
          memberCount={memberCount}
          sender={viewer}
          credits={credits}
          canSeeBalance={canSeeBalance}
          onNeedChange={openEmail}
          onClose={closeEmail}
        />
      </>
    );
  }

  if (recipients.length === 0) return null;
  const owner = displayName(recipients[0]);
  return (
    <>
      <ContactButton
        label={hasPlanEnded(plan) ? `Ask ${owner} to renew` : `Ask ${owner}`}
        onClick={() => setIsAsking(true)}
      />
      <AskOwnerDialog
        isOpen={isAsking}
        plan={plan}
        orgName={orgName}
        recipients={recipients}
        sender={viewer}
        onClose={() => setIsAsking(false)}
      />
    </>
  );
}

function ContactButton({
  label,
  onClick,
}: {
  label: string;
  onClick: () => void;
}) {
  return (
    <Button
      variant="secondary"
      size="small"
      leadingIcon={Mail01Icon}
      onClick={onClick}
    >
      {label}
    </Button>
  );
}

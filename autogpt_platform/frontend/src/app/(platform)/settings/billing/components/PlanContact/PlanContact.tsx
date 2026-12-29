"use client";

import { Mail01Icon } from "@hugeicons/core-free-icons";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Button } from "@/components/atoms/Button/Button";

import type { EmailNeed } from "./autogpt-message";
import { AskOwnerDialog } from "./components/AskOwnerDialog";
import { EmailAutoGPTDialog } from "./components/EmailAutoGPTDialog";
import { firstName } from "./message";
import { displayName, hasPlanEnded } from "./owner-message";
import { usePlanContact } from "./usePlanContact";

// Whom to write to about a team organization's plan, with the message already
// written: AutoGPT for those who can renew it, its owner for everyone else.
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
    askOwner,
    stopAsking,
  } = usePlanContact();

  if (!plan) return null;

  if (plan.can_renew) {
    const { label, start } = emailButton(plan);
    return (
      <>
        <ContactButton label={label} onClick={() => openEmail(start)} />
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

  const owner = recipients[0]
    ? displayName(recipients[0])
    : firstName(plan.owner_name);
  if (!owner) return null;
  return (
    <>
      <ContactButton
        label={hasPlanEnded(plan) ? `Ask ${owner} to renew` : `Ask ${owner}`}
        onClick={askOwner}
      />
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

function emailButton({ state }: OrgPlanResponse): {
  label: string;
  start: EmailNeed;
} {
  switch (state) {
    case "grace":
    case "ended":
      return { label: "Email AutoGPT to renew", start: "time" };
    case "canceled":
      return { label: "Email AutoGPT to start a new one", start: "seats" };
    case "none":
      return { label: "Email AutoGPT to set one up", start: "seats" };
    default:
      return { label: "Email AutoGPT", start: "seats" };
  }
}

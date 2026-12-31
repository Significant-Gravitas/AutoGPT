"use client";

import {
  Copy01Icon,
  MailSend01Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { toast } from "@/components/molecules/Toast/use-toast";

import { firstName, personName, wordsFor } from "../helpers";
import { handoverMail, mailText, mailtoHref } from "../mail";
import { hasBilling } from "../plan";

export const HANDED_OVER_CARD_ID = "org-handed-over";

interface Props {
  orgName: string;
  newOwner: OrgMemberResponse;
  currentMember: OrgMemberResponse;
  members: OrgMemberResponse[];
  plan: OrgPlanResponse | undefined;
  onDone: () => void;
}

// What the old owner sees once somebody else owns the organization.
export function HandedOverCard({
  orgName,
  newOwner,
  currentMember,
  members,
  plan,
  onDone,
}: Props) {
  const name = firstName(newOwner);
  const { them, theirs } = wordsFor(newOwner);
  const isBillingManager = currentMember.is_billing_manager;
  const mail = handoverMail({
    orgName,
    newOwner: {
      email: newOwner.email,
      name: newOwner.name?.trim() ? name : null,
    },
    senderName: personName(currentMember),
    credits: hasBilling(plan)
      ? {
          isSenderBillingManager: isBillingManager,
          areOthersTold: members.some(
            (member) => member.is_billing_manager && !member.is_owner,
          ),
        }
      : null,
    membersUrl: `${window.location.origin}/settings/organization`,
  });

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(mailText(mail));
      toast({ title: "Note copied", variant: "success" });
    } catch {
      toast({ title: "Couldn't copy the note", variant: "destructive" });
    }
  }

  return (
    <section
      id={HANDED_OVER_CARD_ID}
      tabIndex={-1}
      aria-label={`${name} owns ${orgName} now`}
      className="flex gap-3 rounded-2xl border border-border-base bg-surface p-4 shadow-sm focus:outline-none"
    >
      <span
        aria-hidden
        className="flex size-8 shrink-0 items-center justify-center rounded-full bg-success-surface"
      >
        <Icon icon={Tick02Icon} size={16} tone="success" />
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-3">
        <div className="flex flex-col gap-0.5">
          <Text
            variant="body"
            as="h2"
            weight="medium"
            className="[overflow-wrap:anywhere]"
          >
            {name} owns {orgName} now
          </Text>
          <Text variant="small" tone="secondary">
            You&apos;re an admin. We don&apos;t email {them} about this, so send
            a note. It says what is now {theirs}
            {hasBilling(plan) && !isBillingManager
              ? ", and asks to keep you on the credits."
              : "."}
          </Text>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            as="NextLink"
            href={mailtoHref(mail)}
            size="small"
            leadingIcon={MailSend01Icon}
          >
            Send {them} a note
          </Button>
          <Button
            variant="secondary"
            size="small"
            leadingIcon={Copy01Icon}
            onClick={handleCopy}
          >
            Copy the note
          </Button>
          <Button variant="ghost" size="small" onClick={onDone}>
            Done
          </Button>
        </div>
      </div>
    </section>
  );
}

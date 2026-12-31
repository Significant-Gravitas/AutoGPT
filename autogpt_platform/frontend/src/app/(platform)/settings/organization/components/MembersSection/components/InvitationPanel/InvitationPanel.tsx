"use client";

import { MailRemove01Icon, MailSend01Icon } from "@hugeicons/core-free-icons";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";

import { flagsToRole } from "../../../../roleAccess";
import { endsSoon, isExpired } from "../../helpers";
import { EnvelopeCircle } from "../EnvelopeCircle";
import { Facts } from "../Facts";
import { LinkBox } from "../LinkBox";
import { NotEmailed } from "../NotEmailed";
import { ShareLinkButton } from "../ShareLinkButton";
import { SidePanel } from "../SidePanel";
import {
  canSendAgain,
  invitationFacts,
  isPlanGone,
  sendAgainLine,
  sentLine,
} from "./helpers";
import { useInvitationPanel } from "./useInvitationPanel";

interface Props {
  org: OrgResponse;
  invitation: InvitationResponse;
  teamNames: string[];
  plan: OrgPlanResponse | undefined;
  isOwner: boolean;
  isAdmin: boolean;
  ownerName: string;
  whoInvites: string;
  isOpen: boolean;
  onClose: () => void;
}

export function InvitationPanel({
  org,
  invitation,
  teamNames,
  plan,
  isOwner,
  isAdmin,
  ownerName,
  whoInvites,
  isOpen,
  onClose,
}: Props) {
  const panel = useInvitationPanel({
    org,
    invitation,
    plan,
    onTakenBack: onClose,
  });
  const { sent } = panel;
  const isOver = isExpired(invitation);
  // An invitation that gives a role is the owner's to manage.
  const givesRole = flagsToRole(invitation) !== "member";
  const canManage = isOwner || (isAdmin && !givesRole);
  const line = sendAgainLine(invitation, plan);
  const isPressing = (isOver || endsSoon(invitation)) && !isPlanGone(plan);
  const isBusy = panel.isSending || panel.isTakingBack;

  if (sent)
    return (
      <SidePanel
        isOpen={isOpen}
        onClose={onClose}
        title={
          sent.isEmailed ? "New invitation sent" : "We couldn't email this one"
        }
      >
        {sent.isEmailed ? (
          <>
            <Text variant="body" tone="secondary">
              We emailed {sent.email} a new link. The earlier link no longer
              works.
            </Text>
            <LinkBox link={sent.link} />
            <Text variant="small" tone="muted">
              Only {sent.email} can use it, until {sent.until}. This is the only
              time it is shown.
            </Text>
          </>
        ) : (
          <NotEmailed sent={sent} plan={plan} />
        )}
        <div className="flex flex-col gap-2 lg:flex-row-reverse">
          <Button onClick={onClose}>Done</Button>
          <ShareLinkButton sent={sent} orgName={org.name} variant="secondary" />
        </div>
      </SidePanel>
    );

  return (
    <SidePanel
      isOpen={isOpen}
      onClose={onClose}
      // The new link is in the answer, and the old one stops working.
      isHeldOpen={panel.isSending}
      picture={<EnvelopeCircle isLarge />}
      title={invitation.email}
      detail={sentLine(invitation)}
    >
      <div className="rounded-xl bg-surface-muted p-3">
        <Facts
          facts={invitationFacts({
            invitation,
            teamNames,
            plan,
            orgName: org.name,
          })}
        />
      </div>
      {canManage ? (
        <>
          {line ? (
            <Text variant="small" tone="secondary">
              {line}
            </Text>
          ) : null}
          {panel.refusal ? (
            <Alert variant="error">
              <AlertDescription>{panel.refusal}</AlertDescription>
            </Alert>
          ) : null}
          <div className="flex flex-col items-center gap-4">
            <Button
              className="w-full"
              variant={isPressing ? "primary" : "secondary"}
              leadingIcon={MailSend01Icon}
              loading={panel.isSending}
              disabled={isBusy || !canSendAgain(invitation, plan)}
              onClick={panel.handleSendAgain}
            >
              Send again
            </Button>
            <Button
              variant="link-quiet"
              size="inline"
              tone={isOver ? "secondary" : "error-strong"}
              leadingIcon={isOver ? undefined : MailRemove01Icon}
              loading={panel.isTakingBack}
              disabled={isBusy}
              onClick={panel.handleTakeBack}
            >
              {isOver ? "Remove from the list" : "Take back the invitation"}
            </Button>
          </div>
        </>
      ) : (
        <Text variant="small" tone="secondary">
          {givesRole
            ? `Only ${ownerName} can send this again${isOver ? "" : " or take it back"}, because it gives a role.`
            : `${whoInvites} can send it again${isOver ? "" : " or take it back"}.`}
        </Text>
      )}
    </SidePanel>
  );
}

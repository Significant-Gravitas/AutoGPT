"use client";

import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { InvitationList } from "./components/InvitationList";
import { InvitationQuestion } from "./components/InvitationQuestion";
import { InvitationWelcome } from "./components/InvitationWelcome";
import { useInvitationSheet } from "./useInvitationSheet";

interface Props {
  isNewAccount?: boolean;
  /** Closed after joining, or with nothing left to answer. */
  onDone?: () => void;
}

/**
 * A waiting invitation, answered over Home. The address opens it
 * (`getInvitationHref`), so any page can lead to it.
 */
export function InvitationSheet({ isNewAccount, onDone }: Props) {
  const sheet = useInvitationSheet({ onDone });
  const { picked, isJoined } = sheet;

  return (
    <Dialog
      variant="compact"
      title={titleFor(picked?.org_name, isJoined)}
      screenReaderTitle={picked ? `You're in ${picked.org_name}` : undefined}
      styling={{ maxWidth: "26rem", minWidth: "auto" }}
      controlled={{
        isOpen: sheet.isOpen,
        set: (open) => {
          if (!open) sheet.handleClose();
        },
      }}
    >
      <Dialog.Content>
        {picked === null ? (
          <InvitationList
            invitations={sheet.invitations}
            onPick={sheet.handlePick}
          />
        ) : isJoined ? (
          <InvitationWelcome
            orgId={picked.org_id}
            orgName={picked.org_name}
            role={picked}
            invitedBy={picked.invited_by}
            isNewAccount={isNewAccount}
            isInSheet
            isEntering={sheet.isEntering}
            onEnter={sheet.handleEnter}
          />
        ) : (
          <InvitationQuestion
            invitation={picked}
            refusal={sheet.refusal}
            isDeclining={sheet.isDeclining}
            isJoining={sheet.isJoining}
            isSendingDecline={sheet.isSendingDecline}
            onJoin={sheet.handleJoin}
            onNotNow={sheet.handleClose}
            onAskToDecline={sheet.askToDecline}
            onDecline={sheet.handleDecline}
            onKeep={sheet.keepInvitation}
          />
        )}
      </Dialog.Content>
    </Dialog>
  );
}

function titleFor(orgName: string | undefined, isJoined: boolean) {
  if (orgName === undefined) return "Invitations for you";
  // The welcome brings its own heading.
  if (isJoined) return undefined;
  // Clear of the ✕, which lies over the header on a computer.
  return <span className="break-words lg:pr-8">Join {orgName}?</span>;
}

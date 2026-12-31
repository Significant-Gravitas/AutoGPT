import { parseAsString, useQueryState } from "nuqs";

import { InvitationList } from "@/components/contextual/InvitationSheet/components/InvitationList";
import { INVITATION_PARAM } from "@/components/contextual/InvitationSheet/helpers";
import { InvitationSheet } from "@/components/contextual/InvitationSheet/InvitationSheet";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

import { noticeFor } from "../copy";
import { InviteCard, InviteHeading } from "./InviteCard";
import { LoadingView } from "./LoadingView";
import { NoticeView } from "./NoticeView";
import { SignedInAs } from "./SignedInAs";

interface Props {
  userEmail: string | null;
  isNewAccount: boolean;
  onSwitchAccount: () => void;
  onDone: () => void;
}

/** A link nothing answers to: often a newer one replaced it, and then the
 *  invitation itself waits in the person's account. */
export function NotFoundView({
  userEmail,
  isNewAccount,
  onSwitchAccount,
  onDone,
}: Props) {
  const [, setParam] = useQueryState(INVITATION_PARAM, parseAsString);
  const { invitations, isLoading } = useWaitingInvitations();
  const isOne = invitations.length === 1;

  if (isLoading) return <LoadingView />;
  return (
    <>
      {invitations.length === 0 ? (
        <NoticeView {...noticeFor("not-found", undefined, null)} isSignedIn />
      ) : (
        <InviteCard>
          <InviteHeading
            title={
              isOne
                ? "This link doesn't work, but an invitation is waiting"
                : `This link doesn't work, but ${invitations.length} invitations are waiting`
            }
          >
            It may have been replaced by a newer one.{" "}
            {isOne ? "This invitation is" : "These invitations are"} in your
            account, ready to answer.
          </InviteHeading>
          <InvitationList
            invitations={invitations}
            onPick={(invitation) => void setParam(invitation.id)}
          />
          <SignedInAs email={userEmail} onSwitchAccount={onSwitchAccount} />
        </InviteCard>
      )}
      <InvitationSheet isNewAccount={isNewAccount} onDone={onDone} />
    </>
  );
}

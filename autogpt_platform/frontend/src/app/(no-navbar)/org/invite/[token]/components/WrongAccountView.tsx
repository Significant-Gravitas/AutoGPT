import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { InvitedBy } from "@/components/contextual/InvitationSheet/components/InvitedBy";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";

import { switchLabel } from "../copy";
import { Address } from "./Address";
import { InviteCard, InviteHeading } from "./InviteCard";

interface Props {
  details: InvitationDetailsResponse;
  userEmail: string | null;
  onSwitchAccount: () => void;
}

/** The server tells an account the invitation wasn't sent to only which
 *  organization it is for and, partly, the address it went to. */
export function WrongAccountView({
  details,
  userEmail,
  onSwitchAccount,
}: Props) {
  return (
    <InviteCard>
      <InvitedBy
        orgName={details.org_name}
        sender={details.invited_by}
        line={`invited you to ${details.org_name}`}
        labelWithoutSender="An invitation to join"
      />
      <InviteHeading
        title={
          <>
            This invitation is for{" "}
            <Address isInHeading>{details.email}</Address>
          </>
        }
      >
        You&apos;re signed in as <Address>{userEmail ?? ""}</Address>, so it
        won&apos;t open from here.
      </InviteHeading>
      <div className="flex flex-col gap-2 md:flex-row md:flex-wrap md:items-center">
        <Button onClick={onSwitchAccount}>{switchLabel(details.email)}</Button>
        <Button as="NextLink" href={HOME_PATH} variant="ghost" tone="secondary">
          Go to AutoGPT
        </Button>
      </div>
      <Text variant="small" tone="muted" className="break-words">
        Switching signs you out, then you sign in or make an account with that
        address. Nothing changes in your <Address>{userEmail ?? ""}</Address>{" "}
        account.
      </Text>
    </InviteCard>
  );
}

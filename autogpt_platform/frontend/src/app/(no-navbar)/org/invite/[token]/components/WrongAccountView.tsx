import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";

import { WRONG_ACCOUNT_ADVICE } from "../copy";

interface Props {
  details: InvitationDetailsResponse;
  userEmail: string | null;
  onSwitchAccount: () => void;
}

export function WrongAccountView({
  details,
  userEmail,
  onSwitchAccount,
}: Props) {
  return (
    <AuthCard title="This invitation is for another account">
      <div className="flex w-full flex-col items-center gap-6">
        <Text variant="body" tone="muted" className="text-center">
          An invitation to join {details.org_name} was sent to {details.email}
          {userEmail ? `, and you're signed in as ${userEmail}` : ""}.
        </Text>
        <Text variant="small" tone="muted" className="text-center">
          {WRONG_ACCOUNT_ADVICE}
        </Text>
        <Button className="w-full" onClick={onSwitchAccount}>
          Sign in with another account
        </Button>
      </div>
    </AuthCard>
  );
}

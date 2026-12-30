import { Clock01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { CheckYourInbox } from "@/components/auth/CheckYourInbox/CheckYourInbox";
import { SignupForm } from "@/components/auth/SignupForm/SignupForm";
import { SignupLegalLine } from "@/components/auth/SignupForm/SignupLegalLine";
import { useSignupForm } from "@/components/auth/SignupForm/useSignupForm";

import { INVITATIONS_STAY_OPEN } from "@/services/org-team/invitation-words";

import { InviteCard, InviteHeading } from "./InviteCard";

interface Props {
  invitePath: string;
  loginRedirect: string;
  onSignedUp: () => Promise<void>;
}

export function SignedOutView({
  invitePath,
  loginRedirect,
  onSignedUp,
}: Props) {
  const signup = useSignupForm({ next: invitePath, onSignedUp });

  if (signup.verificationEmail) {
    return (
      <InviteCard isNarrow>
        <CheckYourInbox
          email={signup.verificationEmail}
          reason="invitation"
          next={invitePath}
          marketingOptOut={signup.optedOut}
          onBack={signup.handleStartAgain}
        />
      </InviteCard>
    );
  }

  return (
    <InviteCard isNarrow>
      <InviteHeading title="You have an invitation">
        It opens only for the address it was sent to. Create an account with
        that address to see who it&apos;s from.
      </InviteHeading>
      <div>
        <SignupForm
          signup={signup}
          submitLabel="Create account"
          submittingLabel="Creating account…"
          dividerLabel="or, with the same address"
          isCompact
          emailNote={
            signup.isAddressTaken ? (
              <Text variant="small" weight="medium" tone="error">
                This address already has an account.{" "}
                <Link href={loginRedirect} variant="secondary" size="small">
                  Sign in
                </Link>{" "}
                to open your invitation.
              </Text>
            ) : null
          }
        >
          <Text variant="body" tone="secondary" align="center" className="mt-4">
            Already have an account?{" "}
            <Link href={loginRedirect} variant="secondary">
              Sign in
            </Link>
          </Text>
          <SignupLegalLine
            optedOut={signup.optedOut}
            onToggle={signup.handleToggleMarketingOptOut}
            disabled={signup.isSigningUp}
            size="small"
            className="mt-4"
          />
        </SignupForm>
      </div>
      <OpenForAWeek />
    </InviteCard>
  );
}

// Signed out, the page can't tell whether the link still works.
function OpenForAWeek() {
  return (
    <div className="flex items-start gap-3 border-t border-separator pt-4">
      <Icon
        icon={Clock01Icon}
        size={16}
        tone="secondary"
        className="mt-0.5 shrink-0"
      />
      <Text variant="small" tone="secondary">
        {INVITATIONS_STAY_OPEN} If your email is older than that, ask the person
        who invited you for a new one first.
      </Text>
    </div>
  );
}

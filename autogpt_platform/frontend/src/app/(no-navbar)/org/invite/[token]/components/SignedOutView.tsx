import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";

interface Props {
  loginRedirect: string;
  signupRedirect: string;
}

export function SignedOutView({ loginRedirect, signupRedirect }: Props) {
  return (
    <AuthCard title="You're invited to an organization">
      <div className="flex w-full flex-col items-center gap-6">
        <Text
          variant="body"
          weight="medium"
          tone="muted"
          className="text-center"
        >
          Create an AutoGPT account, or sign in, with the email address the
          invitation was sent to. You&apos;ll come back here to accept it.
        </Text>
        <Button as="NextLink" href={signupRedirect} className="w-full">
          Create an account
        </Button>
        <AuthCard.BottomText
          text="Already have an account?"
          link={{ text: "Sign in", href: loginRedirect }}
        />
      </div>
    </AuthCard>
  );
}

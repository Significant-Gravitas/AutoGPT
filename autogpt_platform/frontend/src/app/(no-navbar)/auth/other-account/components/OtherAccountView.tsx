import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";

interface Props {
  userEmail: string | null;
  isSigningOut: boolean;
  onSignOut: () => void;
}

export function OtherAccountView({
  userEmail,
  isSigningOut,
  onSignOut,
}: Props) {
  return (
    <AuthCard title="This link is for another account">
      <div className="flex w-full flex-col items-center gap-6">
        <Text variant="body" tone="muted" className="text-center break-words">
          {userEmail
            ? `You're still signed in as ${userEmail}.`
            : "You're still signed in to your own account."}{" "}
          To use the link, sign out, then open it again.
        </Text>
        <Text variant="small" tone="muted" className="text-center">
          If you didn&apos;t ask for this link, you can ignore it.
        </Text>
        <div className="flex w-full flex-col gap-3">
          <Button as="NextLink" href="/home" className="w-full">
            Go to AutoGPT
          </Button>
          <Button
            variant="outline"
            className="w-full"
            loading={isSigningOut}
            onClick={onSignOut}
          >
            Sign out
          </Button>
        </div>
      </div>
    </AuthCard>
  );
}

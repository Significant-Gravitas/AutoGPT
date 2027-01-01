import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";

export function SignedOutView() {
  return (
    <AuthCard title="You're signed out">
      <div className="flex w-full flex-col items-center gap-6">
        <Text variant="body" tone="muted" className="text-center">
          Open the link in your email again to use it.
        </Text>
        <Button
          as="NextLink"
          href="/login"
          variant="outline"
          className="w-full"
        >
          Sign in to AutoGPT
        </Button>
      </div>
    </AuthCard>
  );
}

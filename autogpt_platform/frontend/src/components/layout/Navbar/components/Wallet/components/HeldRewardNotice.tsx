import { Text } from "@/components/atoms/Text/Text";
import { VerifyEmailNotice } from "@/components/auth/VerifyEmailNotice/VerifyEmailNotice";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";

export function HeldRewardNotice() {
  const isVerified = useAuthStore((state) => state.user?.email_verified);
  // A reward that failed to pay is held too, from anyone.
  if (!isVerified) return <VerifyEmailNotice />;
  return (
    <Text variant="body-sm" tone="secondary" className="mt-3">
      {
        "We're adding the credits on hold. If they don't show up, check back later."
      }
    </Text>
  );
}

import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";

export function SessionUnknownView() {
  return (
    <AuthCard title="We couldn't load your account">
      <Text variant="body" tone="muted" className="text-center">
        Check your connection and reload the page.
      </Text>
    </AuthCard>
  );
}

import { Text } from "@/components/atoms/Text/Text";
import { useAuth } from "@/lib/auth/hooks/useAuth";

export function PaywallTeamPlanTitle() {
  const { user } = useAuth();
  return (
    <span className="flex min-w-0 flex-col gap-1 pr-10">
      <Text variant="small" as="span" tone="muted" className="break-words">
        Set up by AutoGPT for {user?.email}
      </Text>
      <span>Your team plan is ready</span>
    </span>
  );
}

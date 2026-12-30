import { Text } from "@/components/atoms/Text/Text";
import { useAuth } from "@/lib/auth/hooks/useAuth";

export function PaywallTeamPlanHeading() {
  const { user } = useAuth();
  return (
    <div className="flex w-full flex-col gap-1 pr-10 text-left">
      <Text variant="small" tone="muted" className="break-words">
        Set up by AutoGPT for {user?.email}
      </Text>
      {/* The dialog's own title is its heading. */}
      <Text variant="h4" as="p">
        Your team plan is ready
      </Text>
    </div>
  );
}

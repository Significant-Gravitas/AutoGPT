import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";
import { Loading03Icon } from "@hugeicons/core-free-icons";

export function LoadingView() {
  return (
    <AuthCard title="Opening your invitation">
      <div className="flex flex-col items-center gap-4" role="status">
        <Icon icon={Loading03Icon} size={48} spin tone="primary" />
        <Text variant="body" weight="medium" tone="muted">
          Loading…
        </Text>
      </div>
    </AuthCard>
  );
}

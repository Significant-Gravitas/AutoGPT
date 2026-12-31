import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Loading03Icon } from "@hugeicons/core-free-icons";

import { InviteCard, InviteHeading } from "./InviteCard";

export function LoadingView() {
  return (
    <InviteCard>
      <InviteHeading title="Opening your invitation" />
      <div className="flex items-center gap-3" role="status">
        <Icon icon={Loading03Icon} size={24} spin tone="muted" />
        <Text variant="body" weight="medium" tone="muted">
          Loading…
        </Text>
      </div>
    </InviteCard>
  );
}

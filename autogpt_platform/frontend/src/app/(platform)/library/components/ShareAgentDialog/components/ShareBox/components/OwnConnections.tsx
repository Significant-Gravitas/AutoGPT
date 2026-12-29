import { Plug01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

export function OwnConnections() {
  return (
    <div className="flex items-start gap-2 border-t border-separator pt-4">
      <Icon
        icon={Plug01Icon}
        size={16}
        tone="secondary"
        className="mt-0.5 shrink-0"
      />
      <Text variant="small" tone="secondary">
        They run it with their own connections, or their team&apos;s. Never
        yours.
      </Text>
    </div>
  );
}

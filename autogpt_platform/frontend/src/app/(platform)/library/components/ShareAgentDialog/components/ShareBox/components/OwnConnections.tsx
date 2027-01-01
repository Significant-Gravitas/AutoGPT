import { Plug01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { organizationPossessive } from "../../../helpers";

interface Props {
  organizationName: string;
}

export function OwnConnections({ organizationName }: Props) {
  return (
    <div className="flex items-start gap-2 border-t border-separator pt-4">
      <Icon
        icon={Plug01Icon}
        size={16}
        tone="secondary"
        className="mt-0.5 shrink-0"
      />
      <Text variant="small" tone="secondary">
        They run it with their own connections, their team&apos;s or{" "}
        {organizationPossessive(organizationName)}. Never yours.
      </Text>
    </div>
  );
}

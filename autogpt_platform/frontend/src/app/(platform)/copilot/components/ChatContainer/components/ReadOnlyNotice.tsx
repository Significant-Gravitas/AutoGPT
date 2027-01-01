import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { AttentionCard } from "@/components/organisms/AttentionCard/AttentionCard";
import type { IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";

interface Props {
  icon: IconSvgElement;
  testID: string;
  /** What can still be done here. */
  action?: ReactNode;
  children: ReactNode;
}

/** Stands where the composer would, in a chat that takes no messages. */
export function ReadOnlyNotice({ icon, testID, action, children }: Props) {
  return (
    <div className="px-3 pt-2 pb-6">
      <AttentionCard.Root
        variant="muted"
        density="relaxed"
        data-testid={testID}
        role="status"
        className="mx-auto w-full max-w-2xl"
      >
        <AttentionCard.Row align="center" justify="center">
          <AttentionCard.Icon>
            <Icon icon={icon} size={16} className="shrink-0" />
          </AttentionCard.Icon>
          <Text variant="small" tone="muted">
            {children}
          </Text>
          {action}
        </AttentionCard.Row>
      </AttentionCard.Root>
    </div>
  );
}

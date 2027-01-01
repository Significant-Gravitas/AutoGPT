import type { IconSvgElement } from "@hugeicons/react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

export interface Fact {
  icon: IconSvgElement;
  text: string;
  isUrgent?: boolean;
}

interface Props {
  facts: Fact[];
}

export function Facts({ facts }: Props) {
  return (
    <ul className="flex flex-col gap-2">
      {facts.map(({ icon, text, isUrgent }) => (
        <li key={text} className="flex items-start gap-3">
          <Icon
            icon={icon}
            size={16}
            tone={isUrgent ? "warning" : "secondary"}
            className="mt-1 shrink-0"
          />
          <Text variant="body" as="span" className="min-w-0 break-words">
            {text}
          </Text>
        </li>
      ))}
    </ul>
  );
}

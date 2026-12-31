import type { IconSvgElement } from "@hugeicons/react";

import { Badge } from "@/components/atoms/Badge/Badge";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

export interface Outcome {
  icon: IconSvgElement;
  title: string;
  detail?: string;
  badge: string;
  isLost?: boolean;
}

interface Props {
  outcomes: Outcome[];
}

// What happens to each thing: a line and its answer.
export function Outcomes({ outcomes }: Props) {
  return (
    <ul className="flex flex-col divide-y divide-separator">
      {outcomes.map(({ icon, title, detail, badge, isLost }) => (
        <li key={title} className="flex items-center gap-3 py-2.5">
          <span
            aria-hidden
            className="flex size-8 shrink-0 items-center justify-center rounded-lg border border-border-base"
          >
            <Icon icon={icon} size={16} tone="secondary" />
          </span>
          <span className="flex min-w-0 flex-1 flex-col">
            <Text as="span" variant="body">
              {title}
            </Text>
            {detail ? (
              <Text as="span" variant="small" tone="muted">
                {detail}
              </Text>
            ) : null}
          </span>
          <Badge variant={isLost ? "error" : "success"} size="small">
            {badge}
          </Badge>
        </li>
      ))}
    </ul>
  );
}

import type { IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  icon: IconSvgElement;
  title: string;
  detail: string;
  // The box behind it has a colour, so its mark is white instead of grey.
  onTint?: boolean;
  action?: ReactNode;
}

export function BoxHeading({ icon, title, detail, onTint, action }: Props) {
  return (
    <div className="flex items-center gap-2.5">
      <span
        className={cn(
          "flex size-8 shrink-0 items-center justify-center rounded-full text-foreground-secondary",
          onTint ? "bg-surface" : "bg-surface-hover",
        )}
      >
        <Icon icon={icon} size={16} />
      </span>
      <div className="flex min-w-0 flex-1 flex-col">
        <Text variant="large" weight="medium" as="h2" className="break-words">
          {title}
        </Text>
        <Text variant="small" tone="secondary" className="break-words">
          {detail}
        </Text>
      </div>
      {action}
    </div>
  );
}

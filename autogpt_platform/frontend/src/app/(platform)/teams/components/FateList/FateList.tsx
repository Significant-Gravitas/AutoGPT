import type { IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";

import { Badge } from "@/components/atoms/Badge/Badge";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

export interface Fate {
  icon: IconSvgElement;
  text: string;
  // Null when there is nothing for something to happen to.
  mark: "Deleted" | "Stops" | "Kept" | null;
  detail?: ReactNode;
  isWarning?: boolean;
}

/** What happens to each thing when someone leaves a team, or a connection is
 *  given away or removed for everyone. */
export function FateList({ fates }: { fates: Fate[] }) {
  return (
    <ul className="flex flex-col divide-y divide-separator">
      {fates.map((fate) => (
        <li key={fate.text} className="flex items-center gap-3 py-3">
          <span
            className={cn(
              "flex size-9 shrink-0 items-center justify-center rounded-lg border",
              fate.isWarning
                ? "border-warning-border bg-warning-surface text-warning-foreground"
                : "border-separator text-foreground-secondary",
            )}
          >
            <Icon icon={fate.icon} size={16} />
          </span>
          <div className="flex min-w-0 flex-1 flex-col items-start">
            <Text variant="body">{fate.text}</Text>
            {typeof fate.detail === "string" ? (
              <Text variant="small" tone="muted">
                {fate.detail}
              </Text>
            ) : (
              fate.detail
            )}
          </div>
          {fate.mark ? (
            <Badge
              variant={fate.mark === "Kept" ? "success" : "error"}
              size="small"
            >
              {fate.mark}
            </Badge>
          ) : null}
        </li>
      ))}
    </ul>
  );
}

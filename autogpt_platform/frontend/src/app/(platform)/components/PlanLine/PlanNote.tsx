import { InformationCircleIcon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  children: string;
  // Layout alone.
  className?: string;
}

// The plan's small grey line where it says only what waits: by an item that
// can't be answered, whose page has the link already or needs none.
export function PlanNote({ children, className }: Props) {
  return (
    <div className={cn("flex items-start gap-2", className)}>
      <Icon
        icon={InformationCircleIcon}
        size={16}
        tone="muted"
        className="mt-0.5 shrink-0"
      />
      <Text variant="small" tone="secondary" className="min-w-0 break-words">
        {children}
      </Text>
    </div>
  );
}

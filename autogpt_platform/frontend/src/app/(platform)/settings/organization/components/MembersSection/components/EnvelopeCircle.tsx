import { Mail01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";

interface Props {
  isLarge?: boolean;
}

export function EnvelopeCircle({ isLarge = false }: Props) {
  return (
    <span
      className={cn(
        "flex shrink-0 items-center justify-center rounded-full border border-dashed border-border-strong",
        isLarge ? "size-12" : "size-8",
      )}
    >
      <Icon icon={Mail01Icon} size={isLarge ? 18 : 14} tone="muted" />
    </span>
  );
}

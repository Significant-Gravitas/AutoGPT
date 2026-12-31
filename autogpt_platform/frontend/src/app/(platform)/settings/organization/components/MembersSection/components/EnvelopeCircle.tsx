import { Mail01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";

export function EnvelopeCircle() {
  return (
    <span className="flex size-8 items-center justify-center rounded-full border border-dashed border-border-strong">
      <Icon icon={Mail01Icon} size={14} tone="muted" />
    </span>
  );
}

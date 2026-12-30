import { Icon } from "@/components/atoms/Icon/Icon";
import { Mail01Icon } from "@hugeicons/core-free-icons";

/** A customer with no organization yet. */
export function CustomerMark() {
  return (
    <span
      aria-hidden="true"
      className="inline-flex size-10 shrink-0 items-center justify-center rounded-md border border-dashed border-border-strong"
    >
      <Icon icon={Mail01Icon} size={18} tone="muted" />
    </span>
  );
}

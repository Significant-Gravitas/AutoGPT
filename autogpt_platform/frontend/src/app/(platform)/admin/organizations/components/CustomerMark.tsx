import { Icon } from "@/components/atoms/Icon/Icon";
import { Mail01Icon } from "@hugeicons/core-free-icons";

interface Props {
  /** The organization's name, once there is one. */
  name?: string;
}

export function CustomerMark({ name }: Props) {
  if (name) {
    return (
      <span
        aria-hidden="true"
        className="inline-flex size-10 shrink-0 items-center justify-center rounded-md bg-surface-inverse text-body font-medium text-foreground-inverse"
      >
        {Array.from(name.trim())[0]?.toUpperCase()}
      </span>
    );
  }
  return (
    <span
      aria-hidden="true"
      className="inline-flex size-10 shrink-0 items-center justify-center rounded-md border border-dashed border-border-strong"
    >
      <Icon icon={Mail01Icon} size={18} tone="muted" />
    </span>
  );
}
